"""Meal Analyzer page (free-text parsing + Food-101 photo classification)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import streamlit as st
from PIL import Image

from nutrion.config import get_logger
from nutrion.nutrition import compute_nutrition, extract_ingredients_free_text
from nutrion.ui.compat import stretch_kwargs

logger = get_logger("nutrion.ui.analyzer_page")


@st.cache_resource
def _load_vision_model() -> tuple[Any | None, str | None]:
    try:
        from nutrion.vision import NutriNetVision

        return NutriNetVision(), None
    except Exception as exc:
        logger.warning("Vision model unavailable: %s", exc)
        return None, str(exc)


def render_analyzer_page(db_manager: Any) -> None:
    st.header("🍽️ Meal Analyzer")
    st.markdown("Analyze your meals from free text or photos and log them to your daily intake.")

    st.subheader("📝 Meal Description")
    meal_description = st.text_area(
        "Describe your meal (what did you eat today?):",
        placeholder="e.g., 150g chicken, 1 cup rice, 1 bowl salad",
        height=100,
    )
    analyze_text = st.button("🔍 Analyze Meal", type="primary")

    st.subheader("📸 Meal Photo")
    uploaded_file = st.file_uploader(
        "Upload a photo of your meal (optional)", type=["png", "jpg", "jpeg"]
    )
    if uploaded_file is not None:
        st.caption(f"Uploaded: {getattr(uploaded_file, 'name', 'image')}")
    analyze_image = st.button("🖼️ Analyze Image")

    if analyze_text:
        if not meal_description.strip():
            st.error("Please describe your meal first!")
        else:
            extraction = extract_ingredients_free_text(meal_description)
            items = extraction.get("items", []) if isinstance(extraction, dict) else []
            if not items:
                st.warning(
                    "Couldn't parse ingredients. Try listing items with quantities, e.g., '150g chicken, 1 cup rice'."
                )
            else:
                result = compute_nutrition(items, allow_local_fallback=True)
                totals = result.get("totals", {})
                details = result.get("details", [])
                if not details or all(v == 0 for v in totals.values()):
                    st.warning("No recognizable foods found. Try common food names or set FDC_API_KEY.")
                else:
                    used_fallback = any(d.get("fdcId") == "local_fallback" for d in details)
                    if used_fallback:
                        st.caption("Using built-in nutrition table fallback (set FDC_API_KEY for full USDA lookup).")

                    st.subheader("🧾 Parsed Ingredients")
                    rows = [
                        {
                            "Item": d["item"].get("name", "-"),
                            "Qty": d["item"].get("quantity", "-"),
                            "Unit": d["item"].get("unit", "-"),
                            "kcal": d["nutrients"].get("calories", 0),
                            "Protein(g)": d["nutrients"].get("protein_g", 0),
                            "Carbs(g)": d["nutrients"].get("carbs_g", 0),
                            "Fat(g)": d["nutrients"].get("fat_g", 0),
                            "Fiber(g)": d["nutrients"].get("fiber_g", 0),
                            "Sugar(g)": d["nutrients"].get("sugar_g", 0),
                        }
                        for d in details
                    ]
                    st.dataframe(rows, **stretch_kwargs())

                    st.subheader("📊 Estimated Totals")
                    st.info(
                        f"Calories: {totals.get('calories', 0)} kcal | "
                        f"Protein: {totals.get('protein_g', 0)} g | "
                        f"Carbs: {totals.get('carbs_g', 0)} g | "
                        f"Fat: {totals.get('fat_g', 0)} g | "
                        f"Fiber: {totals.get('fiber_g', 0)} g | "
                        f"Sugar: {totals.get('sugar_g', 0)} g"
                    )

                    if st.session_state.user_data:
                        meal_log_id = db_manager.save_meal_log(
                            st.session_state.user_data["id"],
                            meal_description,
                            uploaded_file.name if uploaded_file else None,
                        )
                        if meal_log_id:
                            db_manager.save_nutrition_analysis(
                                meal_log_id,
                                calories=totals.get("calories", 0),
                                protein=totals.get("protein_g", 0),
                                carbs=totals.get("carbs_g", 0),
                                fat=totals.get("fat_g", 0),
                                recommendation="Auto-estimated from ingredients",
                                sugar=totals.get("sugar_g", 0),
                                fiber=totals.get("fiber_g", 0),
                            )

    if analyze_image:
        if uploaded_file is None:
            st.warning("Upload a meal photo first.")
        else:
            model, err = _load_vision_model()
            if err or model is None:
                st.error(f"Food vision model unavailable: {err}")
            else:
                try:
                    image = Image.open(uploaded_file).convert("RGB")
                    st.image(image, caption="Meal photo", width=400)
                    with st.spinner("Analyzing image..."):
                        results = model.analyze_image(image)
                    if not results:
                        st.error("No prediction returned from image analyzer.")
                    else:
                        item = results[0]
                        name = item.get("name", "unknown_food")
                        conf = float(item.get("confidence", 0.0))
                        portion = float(item.get("portion", 200.0))
                        display_name = name.replace("_", " ")

                        nut_res = compute_nutrition(
                            [{"name": display_name, "quantity": portion, "unit": "g"}],
                            allow_local_fallback=True,
                        )
                        nutrition = nut_res.get("totals") or {}
                        advice = model.get_health_recommendations(nutrition)

                        st.success(f"Prediction: {display_name} ({conf * 100:.1f}% confidence)")
                        st.caption(f"Estimated portion: {int(round(portion))} g")
                        if item.get("top_k"):
                            top_str = ", ".join(
                                f"{cls.replace('_', ' ')} ({p * 100:.1f}%)"
                                for _, cls, p in item["top_k"]
                            )
                            st.caption(f"Top-3 candidates: {top_str}")

                        st.dataframe(
                            [
                                {
                                    "Calories (kcal)": nutrition.get("calories", 0),
                                    "Protein (g)": nutrition.get("protein_g", 0),
                                    "Carbs (g)": nutrition.get("carbs_g", 0),
                                    "Fat (g)": nutrition.get("fat_g", 0),
                                    "Fiber (g)": nutrition.get("fiber_g", 0),
                                }
                            ],
                            **stretch_kwargs(),
                        )
                        if advice:
                            st.info(f"💡 {advice}")

                        if st.session_state.user_data:
                            meal_desc = meal_description or f"Image: {display_name}"
                            meal_log_id = db_manager.save_meal_log(
                                st.session_state.user_data["id"],
                                meal_desc,
                                getattr(uploaded_file, "name", None),
                            )
                            if meal_log_id:
                                db_manager.save_nutrition_analysis(
                                    meal_log_id,
                                    calories=float(nutrition.get("calories", 0) or 0),
                                    protein=float(nutrition.get("protein_g", 0) or 0),
                                    carbs=float(nutrition.get("carbs_g", 0) or 0),
                                    fat=float(nutrition.get("fat_g", 0) or 0),
                                    recommendation="Image-based estimate (Food-101)",
                                    sugar=float(nutrition.get("sugar_g", 0) or 0),
                                    fiber=float(nutrition.get("fiber_g", 0) or 0),
                                )
                                st.success("Saved analysis to your log.")
                except Exception as exc:
                    logger.exception("Image analysis failed: %s", exc)
                    st.error(f"Image analysis failed: {exc}")

    st.divider()
    st.subheader("📒 Today's Logged Meals")
    if not st.session_state.user_data:
        st.info("Please log in to view your meal analyses.")
        return

    uid = st.session_state.user_data["id"]
    today_utc = datetime.now(UTC).date()
    logs = db_manager.get_user_meal_logs(uid, limit=100) or []
    entries = []
    for m in logs:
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
        entries.append(
            {
                "id": m.get("id"),
                "Description": m.get("meal_description", "-"),
                "Calories (kcal)": round(float(ana.get("calories", 0) or 0), 1),
                "Protein (g)": round(float(ana.get("protein_g", 0) or 0), 1),
                "Carbs (g)": round(float(ana.get("carbs_g", 0) or 0), 1),
                "Fat (g)": round(float(ana.get("fat_g", 0) or 0), 1),
            }
        )

    if entries:
        with st.expander("Maintenance", expanded=False):
            if st.button("Clear previous days", key="clear_prev_days"):
                if db_manager.delete_user_meals_not_today(uid, today_utc.isoformat()):
                    st.success("Cleared older entries.")
                    st.rerun()
                else:
                    st.error("Failed to clear older entries.")

        for entry in entries:
            c1, c2, c3 = st.columns([6, 4, 1])
            with c1:
                st.write(entry["Description"])
            with c2:
                st.write(
                    f"{entry['Calories (kcal)']} kcal · "
                    f"Protein: {entry['Protein (g)']} g · "
                    f"Carbs: {entry['Carbs (g)']} g · "
                    f"Fat: {entry['Fat (g)']} g"
                )
            with c3:
                if st.button("Remove", key=f"remove_{entry['id']}"):
                    if db_manager.delete_meal_log(entry["id"]):
                        st.rerun()
                    else:
                        st.error("Failed to remove entry.")
    else:
        st.info("No meals logged today. Analyze a meal above to see it here.")
