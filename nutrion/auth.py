"""Authentication manager supporting Supabase Auth and local session-state fallback."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from typing import Any

import streamlit as st
from sqlalchemy import create_engine, text
from supabase import create_client

from nutrion.config import get_logger, get_settings
from nutrion.database import DatabaseManager

logger = get_logger("nutrion.auth")

_PBKDF2_ITERATIONS = 100_000


class AuthManager:
    def __init__(self, db_manager: DatabaseManager | None = None):
        settings = get_settings()
        self.db = db_manager or DatabaseManager()
        self.database_url = settings.database_url
        self.supabase_url = settings.supabase_url
        self.supabase_key = settings.supabase_public_key

        self.supabase = None
        if self.supabase_url and self.supabase_key:
            try:
                self.supabase = create_client(self.supabase_url, self.supabase_key)
            except Exception as exc:
                logger.exception("Failed to initialize Supabase Auth client: %s", exc)
                self.supabase = None

        self.engine = None
        if self.supabase is None and self.database_url:
            try:
                self.engine = create_engine(self.database_url)
            except Exception as exc:
                logger.warning("SQLAlchemy engine unavailable (%s); using local fallback", exc)
                self.engine = None

    @staticmethod
    def hash_password(password: str, salt: str | None = None) -> str:
        """Hash password using salted PBKDF2-HMAC-SHA256."""
        salt_hex = salt or secrets.token_hex(16)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            _PBKDF2_ITERATIONS,
        )
        return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt_hex}${dk.hex()}"

    @staticmethod
    def verify_password(password: str, stored_hash: str) -> bool:
        """Verify password against a salted PBKDF2 hash (with legacy SHA-256 fallback)."""
        if stored_hash.startswith("pbkdf2_sha256$"):
            try:
                _, iter_str, salt_hex, expected_hex = stored_hash.split("$", 3)
                dk = hashlib.pbkdf2_hmac(
                    "sha256",
                    password.encode("utf-8"),
                    bytes.fromhex(salt_hex),
                    int(iter_str),
                )
                return hmac.compare_digest(dk.hex(), expected_hex)
            except Exception:
                return False
        legacy = hashlib.sha256(password.encode("utf-8")).hexdigest()
        return hmac.compare_digest(legacy, stored_hash)

    def _upsert_user_profile(self, user_id: str, email: str, full_name: str) -> None:
        if self.supabase is not None:
            try:
                self.supabase.table("users").upsert(
                    {
                        "id": user_id,
                        "email": email,
                        "full_name": full_name,
                    },
                    on_conflict="id",
                ).execute()
                return
            except Exception as exc:
                logger.warning("Could not upsert user profile via Supabase REST: %s", exc)
        if not self.engine:
            return
        try:
            with self.engine.connect() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO users (id, email, full_name, created_at, updated_at)
                        VALUES (:id, :email, :full_name, NOW(), NOW())
                        ON CONFLICT (email) DO UPDATE SET
                            full_name = EXCLUDED.full_name,
                            updated_at = NOW()
                        """
                    ),
                    {"id": user_id, "email": email, "full_name": full_name},
                )
                conn.commit()
        except Exception as exc:
            logger.warning("Could not upsert user profile in Postgres: %s", exc)

    def logout(self) -> None:
        if self.supabase is not None:
            try:
                self.supabase.auth.sign_out()
            except Exception as exc:
                logger.debug("Supabase sign_out warning: %s", exc)

    def signup(self, email: str, password: str, full_name: str) -> bool:
        """Register a new user via Supabase Auth or local session-state fallback."""
        email = (email or "").strip().lower()
        full_name = (full_name or "").strip()
        try:
            if self.supabase:
                try:
                    response = self.supabase.auth.sign_up(
                        {
                            "email": email,
                            "password": password,
                            "options": {"data": {"full_name": full_name}},
                        }
                    )
                    if response.user:
                        session = getattr(response, "session", None)
                        access_token = getattr(session, "access_token", None)
                        if access_token:
                            self.supabase.postgrest.auth(access_token)
                        user_id = str(response.user.id)
                        user_email = response.user.email or email
                        self._upsert_user_profile(user_id, user_email, full_name)
                        if (
                            hasattr(response.user, "email_confirmed_at")
                            and response.user.email_confirmed_at is None
                        ):
                            st.success(
                                "Account created! Please check your email to verify your account before logging in."
                            )
                        else:
                            st.success("Account created! You can now log in.")
                        return True
                    st.error("Failed to create account - no user returned.")
                    return False
                except Exception as signup_error:
                    error_msg = str(signup_error)
                    logger.warning("Supabase signup failed for %s: %s", email, error_msg)
                    low = error_msg.lower()
                    if (
                        "already registered" in low
                        or "already exists" in low
                        or "email address not valid" in low
                    ):
                        st.error("Email already registered or invalid.")
                    elif "password" in low:
                        st.error("Password does not meet requirements (at least 8 characters).")
                    else:
                        st.error(f"Failed to create account: {error_msg}")
                    return False

            # Local fallback when Supabase Auth is not configured
            if "registered_users" not in st.session_state:
                st.session_state.registered_users = {}
            if email in st.session_state.registered_users:
                st.error("Email already registered.")
                return False

            user_id = str(uuid.uuid4())
            st.session_state.registered_users[email] = {
                "id": user_id,
                "email": email,
                "password_hash": self.hash_password(password),
                "full_name": full_name,
            }
            self._upsert_user_profile(user_id, email, full_name)
            st.success("Account created locally! You can now log in.")
            return True
        except Exception as exc:
            logger.exception("Unexpected signup error: %s", exc)
            st.error(f"Error during signup: {exc}")
            return False

    def login(self, email: str, password: str) -> dict[str, Any] | None:
        """Authenticate user and return user profile dict."""
        email = (email or "").strip().lower()
        try:
            if self.supabase:
                try:
                    response = self.supabase.auth.sign_in_with_password(
                        {"email": email, "password": password}
                    )
                    if response.user:
                        session = getattr(response, "session", None)
                        access_token = getattr(session, "access_token", None)
                        if access_token:
                            self.supabase.postgrest.auth(access_token)
                        user_id = str(response.user.id)
                        user_email = response.user.email or email
                        meta = getattr(response.user, "user_metadata", None) or {}
                        default_name = (
                            meta.get("full_name")
                            or (user_email.split("@")[0] if user_email else "User")
                        )
                        try:
                            existing = (
                                self.supabase.table("users")
                                .select("id, email, full_name")
                                .eq("id", user_id)
                                .limit(1)
                                .execute()
                                .data
                                or []
                            )
                            if existing:
                                row = existing[0]
                                logger.info("User login ok | backend=supabase | user_id=%s", user_id)
                                return {
                                    "id": str(row["id"]),
                                    "email": row.get("email") or user_email,
                                    "full_name": row.get("full_name") or default_name,
                                }
                            self._upsert_user_profile(user_id, user_email, default_name)
                        except Exception as exc:
                            logger.warning("Profile sync failed after login: %s", exc)
                        logger.info("User login ok | backend=supabase | user_id=%s", user_id)
                        return {
                            "id": user_id,
                            "email": user_email,
                            "full_name": default_name,
                        }
                    return None
                except Exception as auth_error:
                    logger.info("Supabase login rejected for %s: %s", email, auth_error)
                    st.error("Invalid email or password.")
                    return None

            registered = st.session_state.get("registered_users", {})
            user_data = registered.get(email)
            if user_data and self.verify_password(password, user_data["password_hash"]):
                return {
                    "id": user_data["id"],
                    "email": user_data["email"],
                    "full_name": user_data["full_name"],
                }
            return None
        except Exception as exc:
            logger.exception("Unexpected login error: %s", exc)
            st.error(f"Error during login: {exc}")
            return None

    def get_user_preferences(self, user_id: str) -> dict[str, Any]:
        return self.db.get_user_preferences(user_id)

    def update_user_preferences(self, user_id: str, preferences: dict[str, Any]) -> bool:
        return self.db.save_user_preferences(user_id, preferences)
