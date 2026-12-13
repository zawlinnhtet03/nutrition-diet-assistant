"""Regression tests for nutrition calculations, charts, parsing, and fallback lookup."""

from __future__ import annotations

from nutrion.nutrition import (
    calculate_bmr,
    calculate_tdee,
    compute_nutrition,
    convert_to_grams,
    create_nutrition_charts,
    extract_ingredients_free_text,
    generate_mock_nutrition_data,
    get_nutrition_recommendation,
    looks_like_meal_text,
    validate_nutrition_input,
)


def test_create_nutrition_charts_returns_figures():
    df = generate_mock_nutrition_data()
    charts = create_nutrition_charts(df)
    assert isinstance(charts, dict)
    assert set(charts.keys()) == {"calories", "macros", "trends"}


def test_looks_like_meal_text_without_name_error():
    assert looks_like_meal_text("150g chicken and rice") is True
    assert looks_like_meal_text("mohinga") is True
    assert looks_like_meal_text("hello world") is False
    assert looks_like_meal_text("") is False


def test_protein_recommendation_uses_g_per_kg_and_handles_zero_calories():
    # 70g protein for a 70kg person = 1.0 g/kg (adequate, not > 2.2 g/kg)
    recs = get_nutrition_recommendation(2000, 70, 250, 65, "maintenance", weight_kg=70.0)
    assert not any("quite high" in r.lower() for r in recs)
    assert not any("increasing protein" in r.lower() for r in recs)

    # Zero calories must not raise ZeroDivisionError
    recs_zero = get_nutrition_recommendation(0, 0, 0, 0, "weight_loss", weight_kg=70.0)
    assert isinstance(recs_zero, list)


def test_bmr_and_tdee():
    bmr_m = calculate_bmr(70, 175, 25, "Male")
    bmr_f = calculate_bmr(60, 165, 25, "Female")
    assert bmr_m > bmr_f
    assert calculate_tdee(bmr_m, "Moderately Active") == bmr_m * 1.55


def test_validate_nutrition_input():
    assert validate_nutrition_input(500, 30, 50, 20) == []
    errs = validate_nutrition_input(0, -1, 10, 10)
    assert len(errs) >= 2


def test_convert_to_grams():
    assert convert_to_grams(2, "piece", "egg") == 100.0
    assert convert_to_grams(1, "cup", "rice") == 180.0
    assert convert_to_grams(0.5, "kg", "chicken") == 500.0


def test_deterministic_extract_and_local_nutrition(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("FDC_API_KEY", raising=False)

    ext = extract_ingredients_free_text("150g chicken, 1 cup rice")
    assert ext["notes"] == "rules"
    assert len(ext["items"]) == 2

    res = compute_nutrition(ext["items"], allow_local_fallback=True)
    assert res["totals"]["calories"] > 400
    assert res["totals"]["protein_g"] > 45
    assert all(d["fdcId"] == "local_fallback" for d in res["details"])
