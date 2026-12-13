"""Thin Streamlit entry point for Nutrion."""

import streamlit as st

st.set_page_config(
    page_title="Nutrion",
    layout="wide",
    page_icon="🥗",
)

from nutrion.ui.main_app import render_app  # noqa: E402

render_app()
