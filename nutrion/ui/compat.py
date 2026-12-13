"""Streamlit version-compatibility helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st


def _parse_version(version_str: str) -> tuple[int, ...]:
    parts = []
    for token in (version_str or "0.0.0").split(".")[:3]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def stretch_kwargs() -> dict[str, Any]:
    """Return width='stretch' on Streamlit >= 1.49, else use_container_width=True."""
    if _parse_version(getattr(st, "__version__", "0.0.0")) >= (1, 49, 0):
        return {"width": "stretch"}
    return {"use_container_width": True}
