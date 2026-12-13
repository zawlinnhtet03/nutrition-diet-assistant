"""Core nutrition calculations, free-text meal parsing, and USDA FDC / local lookup."""

from __future__ import annotations

import json
import random
import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
import plotly.express as px

from nutrion.config import get_logger, get_settings

logger = get_logger("nutrion.nutrition")

KNOWN_FOODS = {
    "rice", "chicken", "egg", "eggs", "tofu", "potato", "pork", "salad", "bread",
    "noodle", "noodles", "pasta", "beef", "fish", "shrimp", "prawn", "milk",
    "yogurt", "banana", "apple", "avocado", "oil", "butter", "cheese", "oats",
    "oatmeal", "salmon", "tuna", "pizza", "burger", "steak", "sushi",
    "spinach", "broccoli", "cabbage", "tomato", "onion", "garlic", "okra",
    "carrot", "pepper", "mala xiang guo", "hot pot", "noodle soup",
    "fried rice", "fried noodles", "laksa", "pho", "ramen",
    "mohinga", "laphet", "shan noodles",
}

_BASIC_GRAM_MAP = {
    ("egg", "piece"): 50.0,
    ("eggs", "piece"): 50.0,
    ("bread", "slice"): 30.0,
    ("rice", "cup"): 180.0,
    ("rice", "bowl"): 200.0,
    ("noodles", "bowl"): 220.0,
    ("noodle", "bowl"): 220.0,
    ("chicken", "cup"): 140.0,
    ("oats", "cup"): 80.0,
    ("milk", "cup"): 240.0,
    ("yogurt", "cup"): 245.0,
    ("apple", "piece"): 182.0,
    ("banana", "piece"): 118.0,
}

_LOCAL_PER_100G: dict[str, dict[str, float]] = {
    "rice": {"calories": 130.0, "protein_g": 2.7, "carbs_g": 28.0, "fat_g": 0.3, "fiber_g": 0.4, "sugar_g": 0.1, "sodium_mg": 1.0},
    "chicken": {"calories": 165.0, "protein_g": 31.0, "carbs_g": 0.0, "fat_g": 3.6, "fiber_g": 0.0, "sugar_g": 0.0, "sodium_mg": 74.0},
    "egg": {"calories": 143.0, "protein_g": 12.6, "carbs_g": 0.7, "fat_g": 9.5, "fiber_g": 0.0, "sugar_g": 0.4, "sodium_mg": 142.0},
    "eggs": {"calories": 143.0, "protein_g": 12.6, "carbs_g": 0.7, "fat_g": 9.5, "fiber_g": 0.0, "sugar_g": 0.4, "sodium_mg": 142.0},
    "tofu": {"calories": 76.0, "protein_g": 8.0, "carbs_g": 1.9, "fat_g": 4.8, "fiber_g": 0.3, "sugar_g": 0.6, "sodium_mg": 7.0},
    "potato": {"calories": 77.0, "protein_g": 2.0, "carbs_g": 17.5, "fat_g": 0.1, "fiber_g": 2.2, "sugar_g": 0.8, "sodium_mg": 6.0},
    "pork": {"calories": 242.0, "protein_g": 27.0, "carbs_g": 0.0, "fat_g": 14.0, "fiber_g": 0.0, "sugar_g": 0.0, "sodium_mg": 62.0},
    "beef": {"calories": 250.0, "protein_g": 26.0, "carbs_g": 0.0, "fat_g": 15.0, "fiber_g": 0.0, "sugar_g": 0.0, "sodium_mg": 72.0},
    "fish": {"calories": 140.0, "protein_g": 22.0, "carbs_g": 0.0, "fat_g": 5.0, "fiber_g": 0.0, "sugar_g": 0.0, "sodium_mg": 60.0},
    "salmon": {"calories": 208.0, "protein_g": 20.0, "carbs_g": 0.0, "fat_g": 13.0, "fiber_g": 0.0, "sugar_g": 0.0, "sodium_mg": 59.0},
    "salad": {"calories": 20.0, "protein_g": 1.5, "carbs_g": 3.5, "fat_g": 0.2, "fiber_g": 1.8, "sugar_g": 1.5, "sodium_mg": 25.0},
    "bread": {"calories": 265.0, "protein_g": 9.0, "carbs_g": 49.0, "fat_g": 3.2, "fiber_g": 2.7, "sugar_g": 5.0, "sodium_mg": 490.0},
    "noodles": {"calories": 138.0, "protein_g": 4.5, "carbs_g": 25.0, "fat_g": 2.1, "fiber_g": 1.2, "sugar_g": 0.6, "sodium_mg": 220.0},
    "pasta": {"calories": 131.0, "protein_g": 5.0, "carbs_g": 25.0, "fat_g": 1.1, "fiber_g": 1.8, "sugar_g": 0.6, "sodium_mg": 6.0},
    "oats": {"calories": 389.0, "protein_g": 16.9, "carbs_g": 66.3, "fat_g": 6.9, "fiber_g": 10.6, "sugar_g": 0.9, "sodium_mg": 2.0},
    "milk": {"calories": 61.0, "protein_g": 3.2, "carbs_g": 4.8, "fat_g": 3.3, "fiber_g": 0.0, "sugar_g": 5.1, "sodium_mg": 43.0},
    "yogurt": {"calories": 59.0, "protein_g": 10.0, "carbs_g": 3.6, "fat_g": 0.4, "fiber_g": 0.0, "sugar_g": 3.2, "sodium_mg": 36.0},
    "banana": {"calories": 89.0, "protein_g": 1.1, "carbs_g": 22.8, "fat_g": 0.3, "fiber_g": 2.6, "sugar_g": 12.2, "sodium_mg": 1.0},
    "apple": {"calories": 52.0, "protein_g": 0.3, "carbs_g": 13.8, "fat_g": 0.2, "fiber_g": 2.4, "sugar_g": 10.4, "sodium_mg": 1.0},
    "pizza": {"calories": 266.0, "protein_g": 11.0, "carbs_g": 33.0, "fat_g": 10.0, "fiber_g": 2.3, "sugar_g": 3.6, "sodium_mg": 598.0},
    "sushi": {"calories": 150.0, "protein_g": 6.0, "carbs_g": 28.0, "fat_g": 1.5, "fiber_g": 0.8, "sugar_g": 3.0, "sodium_mg": 420.0},
    "burger": {"calories": 295.0, "protein_g": 17.0, "carbs_g": 24.0, "fat_g": 14.0, "fiber_g": 1.3, "sugar_g": 4.2, "sodium_mg": 497.0},
    "steak": {"calories": 271.0, "protein_g": 26.0, "carbs_g": 0.0, "fat_g": 18.0, "fiber_g": 0.0, "sugar_g": 0.0, "sodium_mg": 54.0},
    "mohinga": {"calories": 115.0, "protein_g": 5.5, "carbs_g": 16.0, "fat_g": 3.2, "fiber_g": 1.2, "sugar_g": 1.0, "sodium_mg": 480.0},
    "shan noodles": {"calories": 145.0, "protein_g": 6.5, "carbs_g": 21.0, "fat_g": 4.0, "fiber_g": 1.4, "sugar_g": 1.5, "sodium_mg": 420.0},
    "mala xiang guo": {"calories": 200.0, "protein_g": 8.0, "carbs_g": 8.0, "fat_g": 14.0, "fiber_g": 1.5, "sugar_g": 2.0, "sodium_mg": 650.0},
}


def generate_mock_nutrition_data() -> pd.DataFrame:
    """Generate 7-day sample nutrition data for demo/testing."""
    end = datetime.now(UTC).date()
    dates = pd.date_range(start=end - timedelta(days=6), end=end, freq="D")
    rows = [
        {
            "date": date,
            "calories": random.randint(1800, 2400),
            "protein": random.randint(80, 150),
            "carbs": random.randint(180, 300),
            "fat": random.randint(50, 100),
            "fiber": random.randint(15, 35),
            "water_liters": round(random.uniform(1.5, 3.5), 1),
        }
        for date in dates
    ]
    return pd.DataFrame(rows)


def looks_like_meal_text(text: str) -> bool:
    """Return True if text contains a digit or a known food keyword."""
    if not text:
        return False
    lowered = text.lower()
    if any(ch.isdigit() for ch in lowered):
        return True
    return any(word in lowered for word in KNOWN_FOODS)


def create_nutrition_charts(nutrition_df: pd.DataFrame) -> dict[str, Any]:
    """Create Plotly charts from a daily nutrition DataFrame."""
    charts: dict[str, Any] = {}
    if nutrition_df is None or nutrition_df.empty:
        return charts

    charts["calories"] = px.line(
        nutrition_df,
        x="date",
        y="calories",
        title="Daily Calorie Intake",
        markers=True,
    )

    latest = nutrition_df.iloc[-1]
    charts["macros"] = px.pie(
        values=[latest["protein"] * 4, latest["fat"] * 9, latest["carbs"] * 4],
        names=["Protein", "Fat", "Carbohydrates"],
        title="Today's Macronutrient Distribution (Calories)",
    )

    charts["trends"] = px.line(
        nutrition_df,
        x="date",
        y=["calories", "protein", "carbs", "fat"],
        title="Weekly Nutrition Trends",
    )
    return charts


def calculate_bmr(weight_kg: float, height_cm: float, age: float, gender: str) -> float:
    """Calculate Basal Metabolic Rate using the Mifflin-St Jeor equation."""
    if (gender or "").strip().lower() == "male":
        return 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + 5.0
    return 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age - 161.0


def calculate_tdee(bmr: float, activity_level: str) -> float:
    """Calculate Total Daily Energy Expenditure."""
    multipliers = {
        "sedentary": 1.2,
        "lightly_active": 1.375,
        "moderately_active": 1.55,
        "very_active": 1.725,
        "extremely_active": 1.9,
    }
    key = (activity_level or "moderately_active").strip().lower().replace(" ", "_")
    return bmr * multipliers.get(key, 1.55)


def get_nutrition_recommendation(
    calories: float,
    protein: float,
    carbs: float,
    fat: float,
    user_goals: str,
    weight_kg: float = 70.0,
) -> list[str]:
    """Generate nutrition recommendations using proper g/kg protein and zero-safe ratios."""
    recommendations: list[str] = []
    safe_weight = max(float(weight_kg or 70.0), 1.0)
    protein_per_kg = float(protein) / safe_weight

    if protein_per_kg < 0.8:
        recommendations.append("Consider increasing protein intake for better muscle maintenance.")
    elif protein_per_kg > 2.2:
        recommendations.append("Your protein intake is quite high - ensure adequate hydration.")

    if calories < 1200:
        recommendations.append("Your calorie intake seems low - consult a healthcare provider.")
    elif calories > 3000:
        recommendations.append("High calorie intake - verify it aligns with your activity level.")

    if calories > 0:
        fat_percentage = (float(fat) * 9.0) / float(calories) * 100.0
        if fat_percentage < 20.0:
            recommendations.append("Consider adding healthy fats like avocados, nuts, or olive oil.")
        elif fat_percentage > 35.0:
            recommendations.append("Try incorporating more lean proteins and complex carbohydrates.")

    goal = (user_goals or "").strip().lower().replace(" ", "_")
    if goal == "weight_loss":
        recommendations.append("For weight loss: aim for a moderate calorie deficit with adequate protein.")
    elif goal == "muscle_gain":
        recommendations.append("For muscle gain: pair adequate protein with a modest calorie surplus.")
    elif goal == "maintenance":
        recommendations.append("For maintenance: keep your daily intake consistent with your TDEE.")

    return recommendations


def validate_nutrition_input(calories: float, protein: float, carbs: float, fat: float) -> list[str]:
    """Validate macro values and calorie consistency."""
    errors: list[str] = []
    if calories <= 0:
        errors.append("Calories must be greater than 0")
    if protein < 0:
        errors.append("Protein cannot be negative")
    if carbs < 0:
        errors.append("Carbohydrates cannot be negative")
    if fat < 0:
        errors.append("Fat cannot be negative")

    if calories > 0:
        calculated = (protein * 4.0) + (carbs * 4.0) + (fat * 9.0)
        if abs(calculated - calories) > calories * 0.2:
            errors.append("Macronutrient values don't align well with total calories")
    return errors


def convert_to_grams(quantity: float, unit: str, food_name: str) -> float:
    unit = (unit or "").lower().strip()
    name = (food_name or "").lower().strip()
    qty = float(quantity)
    if unit in ("g", "gram", "grams"):
        return qty
    if unit in ("kg", "kilogram", "kilograms"):
        return qty * 1000.0
    if unit in ("ml",):
        return qty
    if unit in ("l", "liter", "litre"):
        return qty * 1000.0
    if unit in ("cup", "cups"):
        return qty * _BASIC_GRAM_MAP.get((name, "cup"), 240.0)
    if unit in ("bowl", "bowls"):
        return qty * _BASIC_GRAM_MAP.get((name, "bowl"), 250.0)
    if unit in ("tbsp", "tablespoon", "tablespoons"):
        return qty * 15.0
    if unit in ("tsp", "teaspoon", "teaspoons"):
        return qty * 5.0
    if unit in ("piece", "pieces", "pc"):
        return qty * _BASIC_GRAM_MAP.get((name, "piece"), 50.0)
    if unit in ("slice", "slices"):
        return qty * _BASIC_GRAM_MAP.get((name, "slice"), 30.0)
    if unit in ("serving", "servings"):
        return qty * _BASIC_GRAM_MAP.get((name, "serving"), 150.0)
    return qty


def _contains_burmese(text: str) -> bool:
    return any(0x1000 <= ord(ch) <= 0x109F or 0xAA60 <= ord(ch) <= 0xAA7F for ch in text)


def _deterministic_extract(text: str) -> dict[str, Any]:
    """Rule-based fallback parser for free-text meals when no LLM is configured."""
    parts = [p.strip() for p in re.split(r",|;|\band\b|\bwith\b|\+", text, flags=re.IGNORECASE) if p.strip()]
    items: list[dict[str, Any]] = []
    qty_unit_re = re.compile(
        r"^(?P<q>\d+(?:\.\d+)?)\s*"
        r"(?P<u>kg|g|grams?|ml|l|liters?|litres?|cups?|bowls?|tbsp|tablespoons?|tsp|teaspoons?|pieces?|pcs?|slices?|servings?)?\s*"
        r"(?:of\s+)?(?P<name>[A-Za-z][A-Za-z0-9\s\-]*)$",
        flags=re.IGNORECASE,
    )
    name_only_re = re.compile(r"^(?:a|an|some\s+)?(?P<name>[A-Za-z][A-Za-z0-9\s\-]*)$", flags=re.IGNORECASE)

    for chunk in parts:
        cleaned = re.sub(r"^(i\s+ate|i\s+had|ate|had|eating)\s+", "", chunk, flags=re.IGNORECASE).strip()
        if not cleaned:
            continue
        match = qty_unit_re.match(cleaned)
        if match:
            qty = float(match.group("q"))
            raw_unit = (match.group("u") or "").lower().rstrip("s")
            unit = raw_unit if raw_unit else ("piece" if qty <= 10 else "g")
            name = match.group("name").strip()
            if name and qty > 0:
                items.append({"name": name, "quantity": qty, "unit": unit})
            continue
        m_name = name_only_re.match(cleaned)
        if m_name:
            name = m_name.group("name").strip()
            if name:
                items.append({"name": name, "quantity": 1.0, "unit": "serving"})

    return {"items": items, "notes": "rules" if items else "no_food_found"}


def extract_ingredients_free_text(text: str) -> dict[str, Any]:
    """Extract structured ingredients from free text (LLM first, deterministic fallback)."""
    text = (text or "").strip()
    if not text:
        return {"items": [], "notes": ""}

    start = time.perf_counter()
    settings = get_settings()
    has_llm_creds = bool(settings.openrouter_api_key or settings.google_api_key or settings.openai_api_key)
    if has_llm_creds:
        try:
            from nutrion.rag.llm_model import get_llm, resolve_llm_provider

            provider = resolve_llm_provider()
            schema_hint = (
                "Return ONLY JSON with this exact shape: "
                '{"items":[{"name":string,"quantity":number,"unit":string}],"notes":string}. '
                "items should include ALL edible foods mentioned, including multi-word dishes. "
                "Support units: g, kg, ml, l, cup, bowl, tbsp, tsp, piece, slice, serving. "
                "Infer a reasonable quantity when not specified (default 1 serving). "
                'If nothing edible is found, return {"items":[],"notes":"no_food_found"}.'
            )
            preface = (
                "If the input is Burmese (Myanmar) language, first translate it to natural English dish names and units, "
                "then perform extraction. Always output the JSON in English. "
                if _contains_burmese(text)
                else ""
            )
            prompt = (
                "You are a nutrition extraction assistant. "
                + preface
                + f"Extract foods with quantities/units from the text below.\n\nTEXT:\n{text}\n\n{schema_hint}"
            )
            model_name = settings.extract_llm_model or settings.llm_model
            llm = get_llm(model_name=model_name, provider=provider)
            resp = llm.invoke(prompt)
            content = getattr(resp, "content", None) or str(resp)
            try:
                data = json.loads(content)
            except Exception:
                match = re.search(r"\{[\s\S]*\}", content)
                data = json.loads(match.group(0)) if match else {}

            raw_items = data.get("items", []) if isinstance(data, dict) else []
            cleaned: list[dict[str, Any]] = []
            for item in raw_items:
                name = str((item or {}).get("name", "")).strip()
                try:
                    qty = float((item or {}).get("quantity", 0))
                except Exception:
                    qty = 0.0
                unit = str((item or {}).get("unit", "g")).strip() or "g"
                if name and qty > 0:
                    cleaned.append({"name": name, "quantity": qty, "unit": unit})
            logger.info(
                "Meal text parsed | provider=%s | items=%d | latency_ms=%.1f",
                provider,
                len(cleaned),
                (time.perf_counter() - start) * 1000.0,
            )
            return {"items": cleaned, "notes": data.get("notes", "llm") if isinstance(data, dict) else "llm"}
        except Exception as exc:
            logger.warning("LLM ingredient extraction failed; using rule-based fallback: %s", exc)

    res = _deterministic_extract(text)
    logger.info(
        "Meal text parsed | provider=rules | items=%d | latency_ms=%.1f",
        len(res.get("items", [])),
        (time.perf_counter() - start) * 1000.0,
    )
    return res


def _fdc_search(name: str, api_key: str) -> dict[str, Any]:
    if not api_key:
        return {}
    try:
        response = httpx.post(
            "https://api.nal.usda.gov/fdc/v1/foods/search",
            params={"api_key": api_key},
            json={
                "query": name,
                "pageSize": 5,
                "dataType": ["Survey (FNDDS)", "SR Legacy", "Branded"],
            },
            timeout=10.0,
        )
        response.raise_for_status()
        foods = (response.json() or {}).get("foods") or []
        if not foods:
            return {}
        return max(foods, key=lambda f: float(f.get("score", 0)))
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        logger.warning(
            "USDA FDC search failed for '%s' (status=%s, err=%s)",
            name,
            status,
            type(exc).__name__,
        )
        return {}


def _extract_per100g(food: dict[str, Any]) -> dict[str, float]:
    targets = {
        "1008": "calories",
        "1003": "protein_g",
        "1004": "fat_g",
        "1005": "carbs_g",
        "1079": "fiber_g",
        "2000": "sugar_g",
        "1093": "sodium_mg",
        "1092": "potassium_mg",
        "1091": "phosphorus_mg",
    }
    nutrients = {k: 0.0 for k in targets.values()}
    if not food:
        return nutrients
    for n in food.get("foodNutrients") or []:
        num = str(n.get("nutrientNumber") or "").strip()
        try:
            val = float(n.get("value", 0.0))
        except Exception:
            val = 0.0
        if num in targets:
            nutrients[targets[num]] = val
            continue
        name = (n.get("nutrientName") or "").lower()
        if ("energy" in name or name == "calories") and nutrients["calories"] == 0.0:
            nutrients["calories"] = val
        elif "protein" in name and nutrients["protein_g"] == 0.0:
            nutrients["protein_g"] = val
        elif (("total lipid" in name) or ("total fat" in name) or (" fat" in name)) and "saturated" not in name and nutrients["fat_g"] == 0.0:
            nutrients["fat_g"] = val
        elif "carbohydrate" in name and nutrients["carbs_g"] == 0.0:
            nutrients["carbs_g"] = val
        elif "fiber" in name and nutrients["fiber_g"] == 0.0:
            nutrients["fiber_g"] = val
        elif ("sugars" in name or name == "sugar") and nutrients["sugar_g"] == 0.0:
            nutrients["sugar_g"] = val
        elif "sodium" in name and nutrients["sodium_mg"] == 0.0:
            nutrients["sodium_mg"] = val
        elif "potassium" in name and nutrients["potassium_mg"] == 0.0:
            nutrients["potassium_mg"] = val
        elif "phosphorus" in name and nutrients["phosphorus_mg"] == 0.0:
            nutrients["phosphorus_mg"] = val
    return nutrients


def _local_nutrition_lookup(item: dict[str, Any]) -> dict[str, float] | None:
    name = (item.get("name") or "").lower().replace("_", " ").strip()
    base = _LOCAL_PER_100G.get(name)
    if base is None:
        for key, vals in _LOCAL_PER_100G.items():
            if key in name or name.startswith(key):
                base = vals
                break
    if base is None:
        return None
    grams = convert_to_grams(item.get("quantity", 100), item.get("unit", "g"), name)
    factor = grams / 100.0
    return {k: round(v * factor, 2) for k, v in base.items()}


def compute_nutrition(items: list[dict[str, Any]], allow_local_fallback: bool = True) -> dict[str, Any]:
    """Compute macro totals using USDA FDC when FDC_API_KEY is set, with optional local fallback."""
    api_key = get_settings().fdc_api_key
    totals = {
        "calories": 0.0,
        "protein_g": 0.0,
        "carbs_g": 0.0,
        "fat_g": 0.0,
        "fiber_g": 0.0,
        "sugar_g": 0.0,
        "sodium_mg": 0.0,
        "potassium_mg": 0.0,
        "phosphorus_mg": 0.0,
    }
    details: list[dict[str, Any]] = []

    for item in items:
        nutrients = None
        source_id: Any = None
        if api_key:
            food = _fdc_search(item.get("name", ""), api_key)
            if food:
                per100 = _extract_per100g(food)
                grams = convert_to_grams(
                    item.get("quantity", 100),
                    item.get("unit", "g"),
                    item.get("name", ""),
                )
                factor = grams / 100.0
                nutrients = {k: round(v * factor, 2) for k, v in per100.items()}
                source_id = food.get("fdcId")

        if nutrients is None and allow_local_fallback:
            local = _local_nutrition_lookup(item)
            if local is not None:
                nutrients = local
                source_id = "local_fallback"

        if nutrients:
            for k in totals:
                totals[k] += nutrients.get(k, 0.0)
            details.append({"item": item, "nutrients": nutrients, "fdcId": source_id})

    totals = {k: round(v, 2) for k, v in totals.items()}
    fdc_hits = sum(1 for d in details if d.get("fdcId") not in (None, "local_fallback"))
    local_hits = sum(1 for d in details if d.get("fdcId") == "local_fallback")

    # Coverage says where each number came from; "unknown" must not be treated as zero intake.
    coverage: dict[str, str] = {}
    for key in totals:
        fdc_values = [d["nutrients"].get(key, 0.0) for d in details if d.get("fdcId") not in (None, "local_fallback")]
        local_values = [d["nutrients"].get(key, 0.0) for d in details if d.get("fdcId") == "local_fallback"]
        if any(value > 0 for value in fdc_values):
            coverage[key] = "fdc"
        elif any(value > 0 for value in local_values):
            coverage[key] = "local"
        else:
            coverage[key] = "unknown"

    logger.info(
        "Nutrition computed | items=%d | usda_fdc=%d | local_fallback=%d | calories=%.1f | k_mg=%s | p_mg=%s",
        len(items),
        fdc_hits,
        local_hits,
        totals["calories"],
        totals["potassium_mg"],
        totals["phosphorus_mg"],
    )
    return {"totals": totals, "details": details, "coverage": coverage}


def extract_ingredients_rules(text: str) -> dict[str, Any]:
    """Rule-based ingredient extraction with no LLM call (used for plan nutrient audits)."""
    return _deterministic_extract(text)
