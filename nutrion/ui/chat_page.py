"""Ask Anything chat page (General RAG, User Coach, and Agent with trace)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import streamlit as st

from nutrion.config import get_logger, get_settings
from nutrion.nutrition import compute_nutrition, extract_ingredients_free_text
from nutrion.services.agent_service import build_agent, run_agent
from nutrion.services.rag_service import init_rag
from nutrion.ui.agent_trace import render_agent_trace
from nutrion.ui.compat import stretch_kwargs

logger = get_logger("nutrion.ui.chat_page")


def _retrieve_docs(retriever: Any, query: str):
    if hasattr(retriever, "invoke"):
        return retriever.invoke(query)
    return retriever.get_relevant_documents(query)


def _group_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse repeated hits from the same source+page into one entry with combined indices."""
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for cite in citations or []:
        if not isinstance(cite, dict):
            continue
        label = str(cite.get("label") or "Source")
        page = str(cite.get("page") or "")
        url = str(cite.get("url") or "")
        key = (label, page, url)
        entry = grouped.setdefault(
            key, {"label": label, "page": page, "url": url, "indices": [], "snippet": ""}
        )
        idx = str(cite.get("index") or "")
        if idx:
            entry["indices"].append(idx)
        if not entry["snippet"] and cite.get("snippet"):
            entry["snippet"] = str(cite["snippet"])
    return list(grouped.values())


def _render_citations(citations: list[dict[str, Any]]) -> None:
    for entry in _group_citations(citations):
        refs = "".join(f"[{i}]" for i in entry["indices"])
        page = entry["page"]
        if entry["url"]:
            st.markdown(f"- **{refs}** [{entry['label']}]({entry['url']})")
        else:
            st.markdown(f"- **{refs}** {entry['label']}")
        detail = " · ".join(part for part in (page, entry["snippet"]) if part)
        if detail:
            st.caption(detail)


def render_chat_page(db_manager: Any, chat_manager: Any) -> None:
    settings = get_settings()
    col1, col2 = st.columns([0.8, 3.2], gap="medium")

    with col1:
        st.subheader("💬 Chat Sessions")
        if "chat_mode" not in st.session_state:
            st.session_state.chat_mode = "General"
        st.radio(
            "Mode",
            # options=["General", "User Coach", "Agent"],
            options=["General", "User Coach"],
            horizontal=True,
            key="chat_mode",
        )

        if st.button("+ New Chat", type="primary", **stretch_kwargs()):
            if st.session_state.user_data:
                new_session_id = chat_manager.create_new_chat_session(
                    st.session_state.user_data["id"],
                    category=st.session_state.chat_mode,
                )
                if new_session_id:
                    st.session_state.current_session_id = new_session_id
                    st.session_state.chat_sessions = chat_manager.get_user_chat_sessions(
                        st.session_state.user_data["id"]
                    )
                    st.rerun()

        if st.session_state.user_data:
            current_user_id = st.session_state.user_data["id"]
            if (
                not st.session_state.chat_sessions
                or st.session_state.get("_last_user_id") != current_user_id
            ):
                st.session_state.chat_sessions = chat_manager.get_user_chat_sessions(current_user_id)
                st.session_state._last_user_id = current_user_id

        if st.session_state.chat_sessions:
            st.write("**Recent Chats:**")
            for session in st.session_state.chat_sessions:
                session_id = session["id"]
                title = session["title"]
                category = session.get("category") or "General"
                is_current = session_id == st.session_state.current_session_id
                button_type = "primary" if is_current else "secondary"
                short_title = f"{title[:25]}..." if len(title) > 25 else title
                prefix = "🟢 " if is_current else "💬 "
                badge = " [Coach]" if category == "User Coach" else f" [{category}]"

                if st.button(
                    prefix + short_title + badge,
                    key=f"session_{session_id}",
                    type=button_type,
                    **stretch_kwargs(),
                ):
                    st.session_state.current_session_id = session_id
                    st.session_state.editing_session_id = None
                    st.rerun()

                if is_current:
                    col_a, col_b = st.columns(2)
                    with col_a:
                        if st.button("✏️", key=f"edit_{session_id}", help="Rename chat"):
                            st.session_state.editing_session_id = session_id
                            st.rerun()
                    with col_b:
                        if st.button("🗑️", key=f"delete_{session_id}", help="Delete chat"):
                            if st.session_state.user_data and chat_manager.delete_chat_session(
                                session_id, st.session_state.user_data["id"]
                            ):
                                st.session_state.chat_sessions = chat_manager.get_user_chat_sessions(
                                    st.session_state.user_data["id"]
                                )
                                st.session_state.current_session_id = None
                                st.session_state.editing_session_id = None
                                st.rerun()

                    if st.session_state.get("editing_session_id") == session_id:
                        new_title = st.text_input(
                            "New title", value=title, key=f"rename_input_{session_id}"
                        )
                        rc1, rc2 = st.columns(2)
                        with rc1:
                            if st.button("Save", key=f"save_rename_{session_id}"):
                                if st.session_state.user_data and chat_manager.update_chat_session_title(
                                    session_id, st.session_state.user_data["id"], new_title
                                ):
                                    st.session_state.chat_sessions = chat_manager.get_user_chat_sessions(
                                        st.session_state.user_data["id"]
                                    )
                                    st.session_state.editing_session_id = None
                                    st.rerun()
                        with rc2:
                            if st.button("Cancel", key=f"cancel_rename_{session_id}"):
                                st.session_state.editing_session_id = None
                                st.rerun()
        else:
            st.info("No chat sessions yet. Start a new chat!")

    with col2:
        st.subheader("Nutrion Chat Assistant")
        st.caption("Ask anything about nutrition, meals, or health goals.")

        if settings.disable_rag:
            st.info(
                "RAG is disabled (DISABLE_RAG=1). Nutrition Plan, Meal Analyzer, Agent macro calculator, and Dashboard remain available."
            )

        if (
            not settings.disable_rag
            and not st.session_state.rag_initialized
            and st.session_state.rag_error is None
        ):
            try:
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    asyncio.set_event_loop(asyncio.new_event_loop())
                rag_ctx = init_rag(settings.rag_config_path)
                st.session_state.qa_chain = rag_ctx["qa_chain"]
                st.session_state.llm = rag_ctx["llm"]
                st.session_state.retriever = rag_ctx.get("retriever")
                st.session_state.rag_initialized = True
            except Exception as exc:
                logger.warning("RAG initialization failed: %s", exc)
                st.session_state.rag_error = str(exc)

        if st.session_state.rag_error and not settings.disable_rag:
            st.warning(f"RAG unavailable: {st.session_state.rag_error}")
            if st.button("↻ Retry RAG init", type="secondary"):
                st.session_state.rag_error = None
                st.session_state.rag_initialized = False
                st.session_state.qa_chain = None
                st.rerun()

        if not st.session_state.current_session_id:
            st.info("Start a new chat session to begin asking questions!")
            return

        current_messages = chat_manager.get_chat_history(
            st.session_state.current_session_id,
            st.session_state.user_data["id"] if st.session_state.user_data else None,
        )
        with st.container(height=480, border=True):
            if not current_messages:
                st.caption("Ask a nutrition question below to start this conversation.")
            for message in current_messages:
                with st.chat_message("user"):
                    st.write(message["user_message"])
                with st.chat_message("assistant"):
                    st.markdown(message["assistant_response"])
                    if message.get("citations"):
                        with st.expander("📚 Sources & Citations", expanded=False):
                            _render_citations(message["citations"])

            if st.session_state.get("last_agent_trace"):
                render_agent_trace(st.session_state.last_agent_trace)

            # Live citations belong to whatever was just asked IN THIS SESSION only.
            live_citations = (
                st.session_state.get("last_citations")
                if st.session_state.get("last_citations_session") == st.session_state.current_session_id
                else None
            )
            last_message_has_citations = bool(current_messages and current_messages[-1].get("citations"))
            if live_citations and not last_message_has_citations:
                with st.expander("📚 Sources & Citations", expanded=False):
                    _render_citations(live_citations)

        prompt = st.chat_input("Ask me about nutrition, recipes, or macros...")
        if not prompt:
            return
        if not st.session_state.user_data:
            st.error("Please log in to start chatting!")
            return

        with st.spinner("Thinking..."):
            assistant_response = ""
            st.session_state.last_agent_trace = []
            st.session_state.last_citations = []
            st.session_state.last_citations_session = st.session_state.current_session_id
            try:
                current_mode = "General"
                for s in st.session_state.chat_sessions or []:
                    if s.get("id") == st.session_state.current_session_id:
                        current_mode = s.get("category") or "General"
                        break

                if current_mode == "Agent":
                    agent = build_agent(
                        qa_chain=st.session_state.qa_chain,
                        extract_ingredients_fn=extract_ingredients_free_text,
                        compute_nutrition_fn=compute_nutrition,
                    )
                    agent_out = run_agent(agent, prompt)
                    assistant_response = agent_out.get("answer") or ""
                    st.session_state.last_agent_trace = agent_out.get("trace") or []
                    for step in st.session_state.last_agent_trace:
                        cites = (step.get("result_meta") or {}).get("citations")
                        if cites:
                            st.session_state.last_citations = cites
                            break
                    if not assistant_response:
                        assistant_response = (
                            "No knowledge-base sources matched this query. Try asking a macro calculation "
                            "(e.g., 'Calculate calories for 150g chicken and 1 cup rice') or configure RAG credentials."
                        )
                elif current_mode == "User Coach":
                    if st.session_state.qa_chain is None:
                        raise RuntimeError("RAG is not initialized. Check LLM and Supabase credentials.")
                    prefs = db_manager.get_user_preferences(st.session_state.user_data["id"]) or {}
                    if not prefs:
                        assistant_response = (
                            "I need your saved profile to personalize advice. "
                            "Go to Nutrition Plan, fill in the form, and click 'Save Data'."
                        )
                    else:
                        prefs_json = json.dumps(prefs, ensure_ascii=False)
                        result = st.session_state.qa_chain.invoke(
                            {"query": prompt, "user_profile": prefs_json}
                        )
                        assistant_response = (
                            result.get("result") if isinstance(result, dict) else str(result)
                        )
                        st.session_state.last_citations = (
                            result.get("citations", []) if isinstance(result, dict) else []
                        )
                else:
                    if st.session_state.qa_chain is None:
                        raise RuntimeError("RAG is not initialized. Check LLM and Supabase credentials.")
                    result = st.session_state.qa_chain.invoke({"query": prompt})
                    assistant_response = (
                        result.get("result") if isinstance(result, dict) else str(result)
                    )
                    st.session_state.last_citations = (
                        result.get("citations", []) if isinstance(result, dict) else []
                    )
            except Exception as exc:
                logger.warning("Chat response failed: %s", exc)
                assistant_response = f"Unable to generate response: {exc}"

            chat_manager.add_message_to_chat(
                st.session_state.current_session_id,
                st.session_state.user_data["id"],
                prompt,
                assistant_response,
                citations=st.session_state.get("last_citations") or [],
            )
            st.rerun()
