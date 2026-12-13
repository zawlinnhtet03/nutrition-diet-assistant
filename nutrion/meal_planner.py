"""Personalized daily macro & meal planner (LLM with deterministic Mifflin-St Jeor fallback)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from nutrion.config import get_logger, get_settings
from nutrion.nutrition import calculate_bmr, calculate_tdee

logger = get_logger("nutrion.meal_planner")

SCHEMA = (
    '{"calories": int, "protein_g": int, "carbs_g": int, "fats_g": int, '
    '"meals": {"breakfast": str, "lunch": str, "snack": str, "dinner": str}}'
)

INSTRUCTION = (
    "You are a nutrition assistant. Given the user's profile, recommend a daily macro breakdown and food suggestions. "
    "Respect allergies, current goals, and dietary preferences (e.g., halal). Keep outputs consistent and realistic. "
    f"Return ONLY minified JSON (no markdown, no commentary) with this schema: {SCHEMA}. "
    "All numbers should be whole integers. Ensure calories ≈ 4*protein_g + 4*carbs_g + 9*fats_g (±10%)."
)

PROMPT_TMPL = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{user_input}

### Response:
"""


def _to_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or value == "":
            return default
        return int(round(float(value)))
    except Exception:
        return default


def validate_and_defaults(fields: dict[str, Any]) -> dict[str, Any]:
    """Coerce types, clamp ranges, and populate safe defaults."""
    f = dict(fields or {})
    f.setdefault("Allergies", "None")
    f.setdefault("Dietary_Preferences", "")
    f.setdefault("Current_Goals", "General health")

    f["Age"] = _to_int(f.get("Age"))
    f["Height_cm"] = _to_int(f.get("Height_cm"))
    f["Weight_kg"] = _to_int(f.get("Weight_kg"))

    try:
        bmi = float(f.get("BMI")) if f.get("BMI") not in (None, "") else None
        f["BMI"] = round(bmi, 1) if bmi is not None else ""
    except Exception:
        f["BMI"] = ""

    if f.get("Age") is not None:
        f["Age"] = max(10, min(100, f["Age"]))
    if f.get("Height_cm") is not None:
        f["Height_cm"] = max(120, min(220, f["Height_cm"]))
    if f.get("Weight_kg") is not None:
        f["Weight_kg"] = max(35, min(250, f["Weight_kg"]))
    return f


def serialize_input(fields: dict[str, Any]) -> str:
    f = validate_and_defaults(fields)
    keys = [
        "Age", "Gender", "Height_cm", "Weight_kg", "BMI", "Allergies",
        "Daily_Steps", "Sleep_Hours", "Current_Goals", "Dietary_Preferences",
        "Exercise_Frequency", "Preferred_Cuisine", "Food_Aversions",
        "Chronic_Disease", "Blood_Pressure", "Cholesterol_Level", "Blood_Sugar_Level",
    ]
    return "\n".join(f"{k}: {'' if f.get(k) is None else f.get(k, '')}" for k in keys)


def _extract_json(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*\}", text or "")
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _deterministic_plan(fields: dict[str, Any]) -> dict[str, Any]:
    f = validate_and_defaults(fields or {})
    weight = f.get("Weight_kg") or 70
    height = f.get("Height_cm") or 170
    age = f.get("Age") or 25
    gender = (f.get("Gender") or "male").lower()
    goal = (f.get("Current_Goals") or "Maintenance").lower()

    bmr = calculate_bmr(weight, height, age, gender)
    activity = (f.get("Exercise_Frequency") or "moderately_active").replace(" ", "_").lower()
    tdee = calculate_tdee(bmr, activity)

    if "loss" in goal:
        calories = int(max(1200, round(tdee - 400)))
    elif "gain" in goal:
        calories = int(round(tdee + 250))
    else:
        calories = int(round(tdee))

    protein_g = int(round(1.6 * weight))
    fat_g = int(round(0.8 * weight))
    remaining_kcal = calories - (protein_g * 4 + fat_g * 9)
    carbs_g = int(max(0, round(remaining_kcal / 4)))

    return {
        "calories": calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fats_g": fat_g,
        "meals": {
            "breakfast": "Oats with Greek yogurt and fruit",
            "lunch": "Lean protein with rice and mixed vegetables",
            "snack": "Handful of nuts or yogurt",
            "dinner": "Grilled chicken or tofu with salad and sweet potato",
        },
        "source": "deterministic_fallback",
    }


def get_plan_json(fields: dict[str, Any], model: str | None = None) -> dict[str, Any]:
    """Return a daily nutrition plan JSON.

    Order of preference:
      1) Provider-agnostic LLM (OpenRouter / Gemini) when configured
      2) Mistral SDK when MISTRAL_API_KEY is set
      3) Deterministic Mifflin-St Jeor fallback
    """
    settings = get_settings()
    user_input = serialize_input(fields)
    constrained_instruction = (
        INSTRUCTION
        + " Ensure halal compliance when requested and strictly avoid listed allergens. "
        + "If fat loss is the goal, set calories below maintenance."
    )
    prompt = PROMPT_TMPL.format(instruction=constrained_instruction, user_input=user_input)

    start = time.perf_counter()
    if settings.openrouter_api_key or settings.google_api_key or settings.openai_api_key:
        try:
            from nutrion.rag.llm_model import get_llm, resolve_llm_provider

            provider = resolve_llm_provider()
            chosen_model = model or settings.plan_llm_model or settings.llm_model
            llm = get_llm(model_name=chosen_model, provider=provider)
            resp = llm.invoke(prompt)
            content = getattr(resp, "content", None) or str(resp)
            parsed = _extract_json(content)
            if parsed is not None:
                logger.info(
                    "Plan generated | provider=%s | model=%s | calories=%s | latency_ms=%.1f",
                    provider,
                    getattr(llm, "model", getattr(llm, "model_name", chosen_model)),
                    parsed.get("calories"),
                    (time.perf_counter() - start) * 1000.0,
                )
                return parsed
            logger.warning("LLM returned non-JSON plan output; falling back.")
        except Exception as exc:
            logger.warning("Provider LLM plan generation failed: %s", exc)

    if settings.mistral_api_key:
        try:
            from mistralai import Mistral

            client = Mistral(api_key=settings.mistral_api_key)
            chosen_mistral = model or settings.mistral_model
            resp = client.chat.complete(
                model=chosen_mistral,
                messages=[{"role": "user", "content": prompt}],
            )
            content = resp.choices[0].message.content
            parsed = _extract_json(content)
            if parsed is not None:
                logger.info(
                    "Plan generated | provider=mistral | model=%s | calories=%s | latency_ms=%.1f",
                    chosen_mistral,
                    parsed.get("calories"),
                    (time.perf_counter() - start) * 1000.0,
                )
                return parsed
            return {"raw": content}
        except Exception as exc:
            logger.warning("Mistral plan generation failed: %s", exc)

    plan = _deterministic_plan(fields)
    logger.info(
        "Plan generated | provider=deterministic_fallback | calories=%s | latency_ms=%.1f",
        plan.get("calories"),
        (time.perf_counter() - start) * 1000.0,
    )
    return plan
