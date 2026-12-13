"""Database manager: Supabase REST API (RLS-native) -> SQLAlchemy -> session-state fallback."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import streamlit as st
from sqlalchemy import create_engine, text
from supabase import Client, create_client

from nutrion.config import get_logger, get_settings

logger = get_logger("nutrion.database")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_iso_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


class DatabaseManager:
    def __init__(
        self,
        database_url: str | None = None,
        supabase_client: Client | None = None,
    ):
        settings = get_settings()
        self.supabase: Client | None = supabase_client
        self.database_url = database_url if database_url is not None else settings.database_url
        self.engine = None

        # Auto-init Supabase client when no explicit database_url override was passed
        if (
            self.supabase is None
            and database_url is None
            and settings.supabase_url
            and settings.supabase_public_key
        ):
            try:
                self.supabase = create_client(settings.supabase_url, settings.supabase_public_key)
            except Exception as exc:
                logger.warning("Could not initialize Supabase DB client: %s", exc)
                self.supabase = None

        if self.supabase is None and self.database_url:
            try:
                self.engine = create_engine(self.database_url)
            except Exception as exc:
                logger.warning("SQLAlchemy engine unavailable (%s); using session fallback", exc)
                self.engine = None

        if self.supabase is None and self.engine is None:
            self._ensure_session_tables()

    @property
    def backend_name(self) -> str:
        if self.supabase is not None:
            return "supabase"
        if self.engine is not None:
            return "sqlalchemy"
        return "session_state"

    @staticmethod
    def _ensure_session_tables() -> None:
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        if "meal_logs" not in st.session_state:
            st.session_state.meal_logs = []
        if "nutrition_analysis" not in st.session_state:
            st.session_state.nutrition_analysis = []
        if "user_preferences" not in st.session_state:
            st.session_state.user_preferences = {}

    def save_chat_message(
        self, user_id: str, user_message: str, assistant_response: str, session_id: str
    ) -> bool:
        try:
            now_iso = _utc_now().isoformat()
            row_id = str(uuid.uuid4())
            if self.supabase is not None:
                self.supabase.table("chat_history").insert(
                    {
                        "id": row_id,
                        "user_id": user_id,
                        "user_message": user_message,
                        "assistant_response": assistant_response,
                        "session_id": session_id,
                        "created_at": now_iso,
                    }
                ).execute()
                return True

            if self.engine:
                with self.engine.connect() as conn:
                    conn.execute(
                        text(
                            """
                            INSERT INTO chat_history (id, user_id, user_message, assistant_response, session_id, created_at)
                            VALUES (:id, :user_id, :user_message, :assistant_response, :session_id, NOW())
                            """
                        ),
                        {
                            "id": row_id,
                            "user_id": user_id,
                            "user_message": user_message,
                            "assistant_response": assistant_response,
                            "session_id": session_id,
                        },
                    )
                    conn.commit()
                    return True

            self._ensure_session_tables()
            st.session_state.chat_history.append(
                {
                    "id": row_id,
                    "user_id": user_id,
                    "user_message": user_message,
                    "assistant_response": assistant_response,
                    "session_id": session_id,
                    "created_at": now_iso,
                }
            )
            return True
        except Exception as exc:
            logger.exception("Error saving chat message: %s", exc)
            st.error(f"Error saving chat message: {exc}")
            return False

    def get_chat_history(self, user_id: str, session_id: str | None = None) -> list[dict[str, Any]]:
        try:
            if self.supabase is not None:
                query = (
                    self.supabase.table("chat_history")
                    .select("id, user_id, user_message, assistant_response, session_id, created_at")
                    .eq("user_id", user_id)
                )
                if session_id:
                    query = query.eq("session_id", session_id)
                rows = query.order("created_at", desc=False).execute().data or []
                return [
                    {
                        "id": str(r["id"]),
                        "user_id": str(r["user_id"]),
                        "user_message": r.get("user_message", ""),
                        "assistant_response": r.get("assistant_response", ""),
                        "session_id": r.get("session_id"),
                        "created_at": str(r.get("created_at", "")),
                    }
                    for r in rows
                ]

            if self.engine:
                with self.engine.connect() as conn:
                    if session_id:
                        result = conn.execute(
                            text(
                                """
                                SELECT id, user_id, user_message, assistant_response, session_id, created_at
                                FROM chat_history
                                WHERE user_id = :user_id AND session_id = :session_id
                                ORDER BY created_at
                                """
                            ),
                            {"user_id": user_id, "session_id": session_id},
                        )
                    else:
                        result = conn.execute(
                            text(
                                """
                                SELECT id, user_id, user_message, assistant_response, session_id, created_at
                                FROM chat_history
                                WHERE user_id = :user_id
                                ORDER BY created_at
                                """
                            ),
                            {"user_id": user_id},
                        )
                    return [
                        {
                            "id": str(row[0]),
                            "user_id": str(row[1]),
                            "user_message": row[2],
                            "assistant_response": row[3],
                            "session_id": row[4],
                            "created_at": row[5].isoformat()
                            if hasattr(row[5], "isoformat")
                            else str(row[5]),
                        }
                        for row in result
                    ]

            self._ensure_session_tables()
            user_chats = [c for c in st.session_state.chat_history if c["user_id"] == user_id]
            if session_id:
                user_chats = [c for c in user_chats if c["session_id"] == session_id]
            return sorted(user_chats, key=lambda x: x["created_at"])
        except Exception as exc:
            logger.exception("Error retrieving chat history: %s", exc)
            st.error(f"Error retrieving chat history: {exc}")
            return []

    def save_meal_log(
        self, user_id: str, meal_description: str, image_path: str | None = None
    ) -> str:
        try:
            meal_log_id = str(uuid.uuid4())
            now_iso = _utc_now().isoformat()

            if self.supabase is not None:
                self.supabase.table("meal_logs").insert(
                    {
                        "id": meal_log_id,
                        "user_id": user_id,
                        "meal_description": meal_description,
                        "meal_time": now_iso,
                        "image_path": image_path,
                        "created_at": now_iso,
                    }
                ).execute()
                logger.info("Meal log saved | backend=supabase | meal_id=%s", meal_log_id)
                return meal_log_id

            if self.engine:
                with self.engine.connect() as conn:
                    conn.execute(
                        text(
                            """
                            INSERT INTO meal_logs (id, user_id, meal_description, meal_time, image_path, created_at)
                            VALUES (:id, :user_id, :meal_description, NOW(), :image_path, NOW())
                            """
                        ),
                        {
                            "id": meal_log_id,
                            "user_id": user_id,
                            "meal_description": meal_description,
                            "image_path": image_path,
                        },
                    )
                    conn.commit()
                    return meal_log_id

            self._ensure_session_tables()
            st.session_state.meal_logs.append(
                {
                    "id": meal_log_id,
                    "user_id": user_id,
                    "meal_description": meal_description,
                    "meal_time": now_iso,
                    "image_path": image_path,
                    "created_at": now_iso,
                }
            )
            return meal_log_id
        except Exception as exc:
            logger.exception("Error saving meal log: %s", exc)
            st.error(f"Error saving meal log: {exc}")
            return ""

    def save_nutrition_analysis(
        self,
        meal_log_id: str,
        calories: float,
        protein: float,
        carbs: float,
        fat: float,
        recommendation: str,
        sugar: float = 0.0,
        fiber: float = 0.0,
    ) -> bool:
        try:
            row_id = str(uuid.uuid4())
            now_iso = _utc_now().isoformat()

            if self.supabase is not None:
                self.supabase.table("nutrition_analysis").insert(
                    {
                        "id": row_id,
                        "meal_log_id": meal_log_id,
                        "calories": float(calories),
                        "protein_g": float(protein),
                        "carbs_g": float(carbs),
                        "fat_g": float(fat),
                        "sugar_g": float(sugar),
                        "fiber_g": float(fiber),
                        "recommendation": recommendation,
                        "created_at": now_iso,
                    }
                ).execute()
                return True

            if self.engine:
                with self.engine.connect() as conn:
                    conn.execute(
                        text(
                            """
                            INSERT INTO nutrition_analysis
                                (id, meal_log_id, calories, protein_g, carbs_g, fat_g, sugar_g, fiber_g, recommendation, created_at)
                            VALUES
                                (:id, :meal_log_id, :calories, :protein_g, :carbs_g, :fat_g, :sugar_g, :fiber_g, :recommendation, NOW())
                            """
                        ),
                        {
                            "id": row_id,
                            "meal_log_id": meal_log_id,
                            "calories": calories,
                            "protein_g": protein,
                            "carbs_g": carbs,
                            "fat_g": fat,
                            "sugar_g": sugar,
                            "fiber_g": fiber,
                            "recommendation": recommendation,
                        },
                    )
                    conn.commit()
                    return True

            self._ensure_session_tables()
            st.session_state.nutrition_analysis.append(
                {
                    "id": row_id,
                    "meal_log_id": meal_log_id,
                    "calories": float(calories),
                    "protein_g": float(protein),
                    "carbs_g": float(carbs),
                    "fat_g": float(fat),
                    "sugar_g": float(sugar),
                    "fiber_g": float(fiber),
                    "recommendation": recommendation,
                    "created_at": now_iso,
                }
            )
            return True
        except Exception as exc:
            logger.exception("Error saving nutrition analysis: %s", exc)
            st.error(f"Error saving nutrition analysis: {exc}")
            return False

    def delete_meal_log(self, meal_log_id: str) -> bool:
        try:
            if self.supabase is not None:
                self.supabase.table("nutrition_analysis").delete().eq("meal_log_id", meal_log_id).execute()
                self.supabase.table("meal_logs").delete().eq("id", meal_log_id).execute()
                return True

            if self.engine:
                with self.engine.connect() as conn:
                    conn.execute(
                        text("DELETE FROM nutrition_analysis WHERE meal_log_id = :meal_log_id"),
                        {"meal_log_id": meal_log_id},
                    )
                    conn.execute(
                        text("DELETE FROM meal_logs WHERE id = :meal_log_id"),
                        {"meal_log_id": meal_log_id},
                    )
                    conn.commit()
                    return True

            self._ensure_session_tables()
            st.session_state.nutrition_analysis = [
                a for a in st.session_state.nutrition_analysis if a.get("meal_log_id") != meal_log_id
            ]
            st.session_state.meal_logs = [
                m for m in st.session_state.meal_logs if m.get("id") != meal_log_id
            ]
            return True
        except Exception as exc:
            logger.exception("Error deleting meal log: %s", exc)
            st.error(f"Error deleting meal log: {exc}")
            return False

    def delete_user_meals_not_today(self, user_id: str, today_iso_date: str) -> bool:
        """Delete meal logs and analyses for `user_id` whose date != `today_iso_date`."""
        try:
            if self.supabase is not None:
                rows = (
                    self.supabase.table("meal_logs")
                    .select("id, meal_time")
                    .eq("user_id", user_id)
                    .execute()
                    .data
                    or []
                )
                old_ids = []
                for row in rows:
                    dt = _parse_iso_datetime(row.get("meal_time"))
                    if dt is None or dt.date().isoformat() != today_iso_date:
                        old_ids.append(str(row["id"]))
                if old_ids:
                    for start in range(0, len(old_ids), 100):
                        batch = old_ids[start : start + 100]
                        self.supabase.table("nutrition_analysis").delete().in_("meal_log_id", batch).execute()
                        self.supabase.table("meal_logs").delete().in_("id", batch).execute()
                return True

            if self.engine:
                with self.engine.connect() as conn:
                    conn.execute(
                        text(
                            """
                            DELETE FROM nutrition_analysis
                            WHERE meal_log_id IN (
                                SELECT id FROM meal_logs
                                WHERE user_id = :user_id AND CAST(meal_time AS DATE) <> CAST(:today AS DATE)
                            )
                            """
                        ),
                        {"user_id": user_id, "today": today_iso_date},
                    )
                    conn.execute(
                        text(
                            """
                            DELETE FROM meal_logs
                            WHERE user_id = :user_id AND CAST(meal_time AS DATE) <> CAST(:today AS DATE)
                            """
                        ),
                        {"user_id": user_id, "today": today_iso_date},
                    )
                    conn.commit()
                    return True

            self._ensure_session_tables()
            kept_meals = []
            dropped_ids = set()
            for meal in st.session_state.meal_logs:
                if meal.get("user_id") != user_id:
                    kept_meals.append(meal)
                    continue
                dt = _parse_iso_datetime(meal.get("meal_time"))
                if dt is not None and dt.date().isoformat() == today_iso_date:
                    kept_meals.append(meal)
                else:
                    dropped_ids.add(meal.get("id"))

            st.session_state.meal_logs = kept_meals
            st.session_state.nutrition_analysis = [
                a for a in st.session_state.nutrition_analysis if a.get("meal_log_id") not in dropped_ids
            ]
            return True
        except Exception as exc:
            logger.exception("Error deleting non-today meals: %s", exc)
            st.error(f"Error deleting non-today meals: {exc}")
            return False

    def get_user_meal_logs(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        try:
            if self.supabase is not None:
                rows = (
                    self.supabase.table("meal_logs")
                    .select("id, user_id, meal_description, meal_time, image_path, created_at")
                    .eq("user_id", user_id)
                    .order("created_at", desc=True)
                    .limit(limit)
                    .execute()
                    .data
                    or []
                )
                return [
                    {
                        "id": str(r["id"]),
                        "user_id": str(r["user_id"]),
                        "meal_description": r.get("meal_description", ""),
                        "meal_time": str(r.get("meal_time", "")),
                        "image_path": r.get("image_path"),
                        "created_at": str(r.get("created_at", "")),
                    }
                    for r in rows
                ]

            if self.engine:
                with self.engine.connect() as conn:
                    result = conn.execute(
                        text(
                            """
                            SELECT id, user_id, meal_description, meal_time, image_path, created_at
                            FROM meal_logs
                            WHERE user_id = :user_id
                            ORDER BY created_at DESC
                            LIMIT :limit
                            """
                        ),
                        {"user_id": user_id, "limit": limit},
                    )
                    return [
                        {
                            "id": str(row[0]),
                            "user_id": str(row[1]),
                            "meal_description": row[2],
                            "meal_time": row[3].isoformat()
                            if hasattr(row[3], "isoformat")
                            else str(row[3]),
                            "image_path": row[4],
                            "created_at": row[5].isoformat()
                            if hasattr(row[5], "isoformat")
                            else str(row[5]),
                        }
                        for row in result
                    ]

            self._ensure_session_tables()
            user_meals = [m for m in st.session_state.meal_logs if m.get("user_id") == user_id]
            user_meals.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            return user_meals[:limit]
        except Exception as exc:
            logger.exception("Error retrieving meal logs: %s", exc)
            st.error(f"Error retrieving meal logs: {exc}")
            return []

    def get_nutrition_analysis_by_meal(self, meal_log_id: str) -> dict[str, Any] | None:
        try:
            if self.supabase is not None:
                rows = (
                    self.supabase.table("nutrition_analysis")
                    .select(
                        "id, meal_log_id, calories, protein_g, carbs_g, fat_g, sugar_g, fiber_g, recommendation, created_at"
                    )
                    .eq("meal_log_id", meal_log_id)
                    .order("created_at", desc=True)
                    .limit(1)
                    .execute()
                    .data
                    or []
                )
                if not rows:
                    return None
                r = rows[0]
                return {
                    "id": str(r["id"]),
                    "meal_log_id": str(r["meal_log_id"]),
                    "calories": float(r.get("calories") or 0),
                    "protein_g": float(r.get("protein_g") or 0),
                    "carbs_g": float(r.get("carbs_g") or 0),
                    "fat_g": float(r.get("fat_g") or 0),
                    "sugar_g": float(r.get("sugar_g") or 0),
                    "fiber_g": float(r.get("fiber_g") or 0),
                    "recommendation": r.get("recommendation"),
                    "created_at": str(r.get("created_at", "")),
                }

            if self.engine:
                with self.engine.connect() as conn:
                    row = conn.execute(
                        text(
                            """
                            SELECT id, meal_log_id, calories, protein_g, carbs_g, fat_g, sugar_g, fiber_g, recommendation, created_at
                            FROM nutrition_analysis
                            WHERE meal_log_id = :meal_log_id
                            ORDER BY created_at DESC
                            LIMIT 1
                            """
                        ),
                        {"meal_log_id": meal_log_id},
                    ).fetchone()
                    if not row:
                        return None
                    return {
                        "id": str(row[0]),
                        "meal_log_id": str(row[1]),
                        "calories": float(row[2] or 0),
                        "protein_g": float(row[3] or 0),
                        "carbs_g": float(row[4] or 0),
                        "fat_g": float(row[5] or 0),
                        "sugar_g": float(row[6] or 0),
                        "fiber_g": float(row[7] or 0),
                        "recommendation": row[8],
                        "created_at": row[9].isoformat()
                        if hasattr(row[9], "isoformat")
                        else str(row[9]),
                    }

            self._ensure_session_tables()
            for analysis in reversed(st.session_state.nutrition_analysis):
                if analysis.get("meal_log_id") == meal_log_id:
                    return analysis
            return None
        except Exception as exc:
            logger.exception("Error retrieving nutrition analysis: %s", exc)
            st.error(f"Error retrieving nutrition analysis: {exc}")
            return None

    def get_user_nutrition_summary(self, user_id: str, days: int = 7) -> dict[str, Any]:
        """Compute nutrition summary from actual logged meals over the past N days."""
        try:
            cutoff = _utc_now() - timedelta(days=max(1, days))
            meals = self.get_user_meal_logs(user_id, limit=500)
            total_meals = 0
            totals = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
            active_days = set()

            for meal in meals:
                dt = _parse_iso_datetime(meal.get("meal_time"))
                if dt is None or dt < cutoff:
                    continue
                ana = self.get_nutrition_analysis_by_meal(meal["id"])
                if not ana:
                    continue
                total_meals += 1
                active_days.add(dt.date())
                totals["calories"] += float(ana.get("calories", 0) or 0)
                totals["protein_g"] += float(ana.get("protein_g", 0) or 0)
                totals["carbs_g"] += float(ana.get("carbs_g", 0) or 0)
                totals["fat_g"] += float(ana.get("fat_g", 0) or 0)

            divisor = max(len(active_days), 1)
            return {
                "total_meals": total_meals,
                "active_days": len(active_days),
                "avg_calories": round(totals["calories"] / divisor, 1),
                "avg_protein": round(totals["protein_g"] / divisor, 1),
                "avg_carbs": round(totals["carbs_g"] / divisor, 1),
                "avg_fat": round(totals["fat_g"] / divisor, 1),
                "days": days,
            }
        except Exception as exc:
            logger.exception("Error computing nutrition summary: %s", exc)
            st.error(f"Error retrieving nutrition summary: {exc}")
            return {}

    def _ensure_user_preferences_table(self) -> None:
        if not self.engine:
            return
        with self.engine.connect() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS user_preferences (
                        user_id uuid PRIMARY KEY,
                        preferences jsonb NOT NULL DEFAULT '{}'::jsonb,
                        updated_at timestamptz NOT NULL DEFAULT NOW()
                    )
                    """
                )
            )
            conn.commit()

    def save_user_preferences(self, user_id: str, preferences: dict[str, Any]) -> bool:
        try:
            if self.supabase is not None:
                self.supabase.table("user_preferences").upsert(
                    {
                        "user_id": user_id,
                        "preferences": dict(preferences),
                        "updated_at": _utc_now().isoformat(),
                    },
                    on_conflict="user_id",
                ).execute()
                logger.info("User preferences saved | backend=supabase | user_id=%s", user_id)
                return True

            if self.engine:
                self._ensure_user_preferences_table()
                with self.engine.connect() as conn:
                    conn.execute(
                        text(
                            """
                            INSERT INTO user_preferences (user_id, preferences, updated_at)
                            VALUES (:user_id, CAST(:preferences AS jsonb), NOW())
                            ON CONFLICT (user_id)
                            DO UPDATE SET preferences = EXCLUDED.preferences, updated_at = NOW()
                            """
                        ),
                        {"user_id": user_id, "preferences": json.dumps(preferences)},
                    )
                    conn.commit()
                    return True

            self._ensure_session_tables()
            st.session_state.user_preferences[user_id] = dict(preferences)
            return True
        except Exception as exc:
            logger.exception("Error saving user preferences: %s", exc)
            st.error(f"Error saving user preferences: {exc}")
            return False

    def get_user_preferences(self, user_id: str) -> dict[str, Any]:
        try:
            if self.supabase is not None:
                rows = (
                    self.supabase.table("user_preferences")
                    .select("preferences")
                    .eq("user_id", user_id)
                    .limit(1)
                    .execute()
                    .data
                    or []
                )
                if not rows:
                    return {}
                prefs = rows[0].get("preferences")
                if isinstance(prefs, str):
                    return json.loads(prefs)
                return dict(prefs) if prefs else {}

            if self.engine:
                self._ensure_user_preferences_table()
                with self.engine.connect() as conn:
                    row = conn.execute(
                        text("SELECT preferences FROM user_preferences WHERE user_id = :user_id"),
                        {"user_id": user_id},
                    ).fetchone()
                    if not row:
                        return {}
                    prefs = row[0]
                    if isinstance(prefs, str):
                        return json.loads(prefs)
                    return dict(prefs) if prefs else {}

            self._ensure_session_tables()
            return dict(st.session_state.user_preferences.get(user_id, {}))
        except Exception as exc:
            logger.exception("Error retrieving user preferences: %s", exc)
            st.error(f"Error retrieving user preferences: {exc}")
            return {}
