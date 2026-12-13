"""Nutrition Dashboard page."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from nutrion.ui.compat import stretch_kwargs


def _delta_str(current: float, target: float, unit: str) -> str:
    if target <= 0:
        return "no target set"
    diff = current - target
    direction = "over" if diff > 0 else "under"
    return f"{abs(int(round(diff)))} {unit} {direction} goal"


def render_dashboard_page(db_manager: Any) -> None:
    st.header("📊 Nutrition Dashboard")
    st.markdown("Visualize your nutrition data and track your daily targets.")

    user_id = st.session_state.user_data["id"] if st.session_state.user_data else None
    prefs = db_manager.get_user_preferences(user_id) if user_id else {}
    plan = prefs.get("Plan_Macros") or {}

    targets = {
        "calories": float(plan.get("calories", 0) or 0),
        "protein_g": float(plan.get("protein_g", 0) or 0),
        "carbs_g": float(plan.get("carbs_g", 0) or 0),
        "fat_g": float(plan.get("fat_g", 0) or 0),
    }

    today_utc = datetime.now(UTC).date()
    totals = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
    if user_id:
        meals = db_manager.get_user_meal_logs(user_id, limit=100) or []
        for m in meals:
            mt = m.get("meal_time")
            try:
                dt_utc = (
                    datetime.fromisoformat(mt.replace("Z", "+00:00"))
                    if isinstance(mt, str)
                    else datetime.now(UTC)
                )
                if dt_utc.date() != today_utc:
                    continue
            except Exception:
                continue
            ana = db_manager.get_nutrition_analysis_by_meal(m.get("id")) or {}
            totals["calories"] += float(ana.get("calories", 0) or 0)
            totals["protein_g"] += float(ana.get("protein_g", 0) or 0)
            totals["carbs_g"] += float(ana.get("carbs_g", 0) or 0)
            totals["fat_g"] += float(ana.get("fat_g", 0) or 0)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📈 Daily Nutrition Breakdown (Actual vs Target)")
        categories = ["Calories", "Protein", "Fat", "Carbs"]
        actual_vals = [
            round(totals["calories"], 2),
            round(totals["protein_g"], 2),
            round(totals["fat_g"], 2),
            round(totals["carbs_g"], 2),
        ]
        target_vals = [
            round(targets["calories"], 2),
            round(targets["protein_g"], 2),
            round(targets["fat_g"], 2),
            round(targets["carbs_g"], 2),
        ]
        df_bar = pd.DataFrame(
            {
                "Nutrient": categories * 2,
                "Value": actual_vals + target_vals,
                "Type": ["Actual"] * 4 + ["Target"] * 4,
                "Unit": ["kcal", "g", "g", "g"] * 2,
            }
        )
        fig_bar = px.bar(
            df_bar,
            x="Nutrient",
            y="Value",
            color="Type",
            barmode="group",
            title="Today's Intake vs Planned Target",
            color_discrete_sequence=px.colors.qualitative.Set2,
            hover_data={"Unit": True, "Type": True, "Nutrient": True},
        )
        st.plotly_chart(fig_bar, **stretch_kwargs())

    with col2:
        st.subheader("🥧 Macronutrient Distribution (by calories)")
        p_kcal = 4 * max(totals["protein_g"], 0.0)
        c_kcal = 4 * max(totals["carbs_g"], 0.0)
        f_kcal = 9 * max(totals["fat_g"], 0.0)
        kcal_sum = p_kcal + c_kcal + f_kcal
        pie_vals = [
            round((p_kcal / kcal_sum * 100.0), 2) if kcal_sum > 0 else 0,
            round((f_kcal / kcal_sum * 100.0), 2) if kcal_sum > 0 else 0,
            round((c_kcal / kcal_sum * 100.0), 2) if kcal_sum > 0 else 0,
        ]
        fig_pie = px.pie(
            values=pie_vals,
            names=["Protein", "Fat", "Carbohydrates"],
            title="Macronutrient Breakdown (% of calories)",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        st.plotly_chart(fig_pie, **stretch_kwargs())

    st.divider()
    st.subheader("🎯 Goals Progress")
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.metric(
            "Calories",
            f"{int(round(totals['calories']))} kcal",
            _delta_str(totals["calories"], targets["calories"], "kcal"),
        )
    with g2:
        st.metric(
            "Protein",
            f"{int(round(totals['protein_g']))} g",
            _delta_str(totals["protein_g"], targets["protein_g"], "g"),
        )
    with g3:
        st.metric(
            "Carbs",
            f"{int(round(totals['carbs_g']))} g",
            _delta_str(totals["carbs_g"], targets["carbs_g"], "g"),
        )
    with g4:
        st.metric(
            "Fats",
            f"{int(round(totals['fat_g']))} g",
            _delta_str(totals["fat_g"], targets["fat_g"], "g"),
        )
