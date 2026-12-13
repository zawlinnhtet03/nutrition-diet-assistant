"""Main Streamlit application layout, auth sidebar, and tab routing."""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import UTC, datetime, timedelta

import streamlit as st

from nutrion.auth import AuthManager
from nutrion.chat_manager import ChatManager
from nutrion.config import get_settings, load_env, sync_streamlit_secrets
from nutrion.database import DatabaseManager
from nutrion.ui.analyzer_page import render_analyzer_page
from nutrion.ui.chat_page import render_chat_page
from nutrion.ui.compat import stretch_kwargs
from nutrion.ui.dashboard_page import render_dashboard_page
from nutrion.ui.plan_page import render_plan_page


def _init_runtime() -> None:
    load_env()
    if hasattr(st, "secrets"):
        sync_streamlit_secrets(st.secrets)
    settings = get_settings()
    os.environ.setdefault("USER_AGENT", settings.user_agent)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())

    if sys.platform.startswith("win") and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _init_session_state() -> None:
    defaults = {
        "login_time": None,
        "authenticated": False,
        "user_data": None,
        "chat_messages": [],
        "current_session_id": None,
        "chat_sessions": [],
        "editing_session_id": None,
        "rag_initialized": False,
        "qa_chain": None,
        "rag_error": None,
        "llm": None,
        "last_agent_trace": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if "auth_manager" not in st.session_state:
        st.session_state.auth_manager = AuthManager()
    if "db_manager" not in st.session_state:
        st.session_state.db_manager = DatabaseManager(
            supabase_client=st.session_state.auth_manager.supabase
        )
        st.session_state.auth_manager.db = st.session_state.db_manager
    if "chat_manager" not in st.session_state:
        st.session_state.chat_manager = ChatManager(
            supabase_client=st.session_state.auth_manager.supabase
        )


def render_app() -> None:
    _init_runtime()
    _init_session_state()
    settings = get_settings()

    st.markdown(
        """
        <style>
          input[type="password"]::-ms-reveal,
          input[type="password"]::-ms-clear { display: none; }
          [data-testid="stMain"] [data-testid="stTabs"] div:has(> [data-testid="stTab"]) {
            width: 100% !important;
            display: flex !important;
            justify-content: space-between !important;
          }
          [data-testid="stMain"] [data-testid="stTab"] {
            flex: 1 1 0% !important;
            justify-content: center !important;
            text-align: center !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    auth_manager = st.session_state.auth_manager
    db_manager = st.session_state.db_manager
    chat_manager = st.session_state.chat_manager

    if st.session_state.authenticated and st.session_state.login_time:
        elapsed = datetime.now(UTC) - st.session_state.login_time
        if elapsed > timedelta(minutes=settings.session_timeout_minutes):
            st.session_state.authenticated = False
            st.session_state.user_data = None
            st.session_state.login_time = None
            st.warning("Session expired. Please log in again.")
            st.stop()

    with st.sidebar:
        st.header("🔐 Authentication")
        if not auth_manager.supabase:
            st.caption("Local demo mode (Supabase Auth not configured).")

        if not st.session_state.authenticated:
            auth_tab1, auth_tab2 = st.tabs(["Login", "Sign Up"])

            with auth_tab1:
                st.subheader("Login")
                with st.form(key="login_form", clear_on_submit=False):
                    login_email = st.text_input("Email", key="login_email")
                    login_password = st.text_input("Password", type="password", key="login_password")
                    login_submitted = st.form_submit_button("Login", **stretch_kwargs())
                if login_submitted:
                    if login_email and login_password:
                        user_data = auth_manager.login(login_email, login_password)
                        if user_data:
                            st.session_state.chat_sessions = []
                            st.session_state.current_session_id = None
                            st.session_state.chat_messages = []
                            st.session_state.authenticated = True
                            st.session_state.user_data = user_data
                            st.session_state.login_time = datetime.now(UTC)
                            st.success("Login successful!")
                            st.rerun()
                        else:
                            st.error("Invalid email or password.")
                    else:
                        st.error("Please fill in all fields.")

            with auth_tab2:
                st.subheader("Sign Up")
                st.info("Create a new account to start tracking your nutrition.")
                with st.form(key="signup_form", clear_on_submit=False):
                    signup_email = st.text_input(
                        "Email", key="signup_email", placeholder="your@email.com"
                    )
                    signup_password = st.text_input(
                        "Password",
                        type="password",
                        key="signup_password",
                        help="Password must be at least 8 characters.",
                    )
                    full_name = st.text_input(
                        "Full Name", key="signup_name", placeholder="Your Full Name"
                    )
                    signup_submitted = st.form_submit_button("Sign Up", **stretch_kwargs())
                if signup_submitted:
                    if signup_email and signup_password and full_name:
                        if len(signup_password) < 8:
                            st.error("Password must be at least 8 characters long.")
                        elif "@" not in signup_email or "." not in signup_email:
                            st.error("Please enter a valid email address.")
                        else:
                            with st.spinner("Creating account..."):
                                auth_manager.signup(signup_email, signup_password, full_name)
                    else:
                        st.error("Please fill in all fields.")
        else:
            user_name = (
                st.session_state.user_data["full_name"] if st.session_state.user_data else "User"
            )
            st.success(f"Welcome, {user_name}!")
            if st.button("Logout", **stretch_kwargs()):
                auth_manager.logout()
                st.session_state.authenticated = False
                st.session_state.user_data = None
                st.session_state.chat_messages = []
                st.session_state.chat_sessions = []
                st.session_state.current_session_id = None
                st.session_state.login_time = None
                st.session_state.pop("_last_user_id", None)
                st.rerun()
            st.divider()

    if st.session_state.authenticated:
        st.markdown(
            """
            <div style="text-align: center;">
                <h2>🍚 <b>Nutrion: Smart Nutrition and Diet Assistant</b> 🥗</h2>
                <p style="font-size: 15px; color: #666;">Your personal nutrition companion</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")

        st.markdown(
            """
            <style>
            .st-key-nutrition_tabs [data-testid="stTab"] p {
                font-size: 22px; /* or e.g. 20px */
                font-weight: 600;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "⚖️ Nutrition Planner",
                "🧠 Chat Assistant",
                "🍽️ Meal Analyzer",
                "📊 Nutrition Dashboard",
            ], key="nutrition_tabs"
        )
        with tab1:
            render_plan_page(db_manager)
        with tab2:
            render_chat_page(db_manager, chat_manager)
        with tab3:
            render_analyzer_page(db_manager)
        with tab4:
            render_dashboard_page(db_manager)
    else:
        st.markdown(
                    """
                    <style>
                    .nutrion-hero-wrap {
                        min-height: 75vh;
                        display: flex;
                        flex-direction: column;
                        align-items: center;
                        justify-content: center;
                        text-align: center;
                        padding: 20px;
                    }
                    .nutrion-hero-wrap h2,
                    .nutrion-hero-wrap h4,
                    .nutrion-hero-wrap p {
                        text-align: center;
                        width: 100%;
                        margin-left: auto;
                        margin-right: auto;
                        padding: 0;
                    }
                    </style>
                    <div class="nutrion-hero-wrap">
                        <h2 style="margin-top: 0; margin-bottom: 8px;">🍚 <b>Welcome to Nutrion</b> 🥗</h2>
                        <h4 style="margin-top: 0; margin-bottom: 16px;">Smart Nutrition and Diet Assistant</h4>
                        <p style="font-size: 15px; color: #666; margin-top: 0; margin-bottom: 0;">
                            Your personal nutrition companion for healthier eating habits
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        # _, col2, _ = st.columns([1, 2, 1])
        # with col2:
        #     st.markdown(
        #         """
        #         <div style="background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; color: white;">
        #             <div style="text-align:center;"><h4>✨ Features</h4></div>
        #             <p>
        #                 🧠 Ask Anything: General RAG, Personal User Coach, and Agent with execution trace<br><br>
        #                 ⚖️ Personalized Plan: Daily macros and meal suggestions from your profile<br><br>
        #                 🍽️ Meal Analyzer: Free-text parsing or Food-101 photo classification + nutrition lookup<br><br>
        #                 📊 Dashboard: Today's intake vs targets and macro breakdown<br><br>
        #                 🔐 Secure &amp; Personal: Supabase Auth or local demo mode
        #             </p>
        #         </div>
        #         """,
        #         unsafe_allow_html=True,
        #     )
        #     st.markdown(
        #         "### 🚀 Get Started\n**Log in or sign up using the sidebar to access all features.**"
        #     )
        # st.markdown("---")
        # st.caption("Nutrion · Powered by AI")
