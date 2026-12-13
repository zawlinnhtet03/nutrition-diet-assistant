"""Attach per-meal nutrient composition to a free-text meal plan.

Free-text meals carry no numbers, so electrolyte ceilings (sodium/potassium/phosphorus) can
only be enforced against a computed composition. This module derives that composition with the
same pipeline the Meal Analyzer uses (rule-based ingredient extraction -> USDA FDC / local
fallback) and reports *coverage*, so an unknown value is never mistaken for zero intake.

Costs nothing in LLM calls: extraction uses the deterministic parser and results are cached per
meal string across repair iterations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nutrion.compliance import MEAL_SLOTS
from nutrion.config import get_logger
from nutrion.nutrition import (
    compute_nutrition,
    extract_ingredients_rules,
)

logger = get_logger("nutrion.plan_nutrients")

_CACHE: dict[str, dict[str, Any]] = {}

NUTRIENT_KEYS = ("calories", "protein_g", "carbs_g", "fat_g", "sodium_mg", "potassium_mg", "phosphorus_mg")


def _meal_composition(
    text: str,
    extract_fn: Callable[[str], dict[str, Any]],
    compute_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    key = " ".join((text or "").lower().split())
    if not key:
        return {"totals": dict.fromkeys(NUTRIENT_KEYS, 0.0), "coverage": {}, "items": 0}
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    parsed = extract_fn(text) or {}
    items = parsed.get("items") or []
    result = compute_fn(items) if items else {"totals": {}, "coverage": {}}
    composition = {
        "totals": {k: float((result.get("totals") or {}).get(k) or 0.0) for k in NUTRIENT_KEYS},
        "coverage": dict(result.get("coverage") or {k: "unknown" for k in NUTRIENT_KEYS}),
        "items": len(items),
    }
    _CACHE[key] = composition
    return composition


def attach_plan_nutrients(
    plan: dict[str, Any],
    *,
    extract_fn: Callable[[str], dict[str, Any]] | None = None,
    compute_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a copy of `plan` with `meal_nutrients`, `nutrient_totals`, `nutrient_coverage`."""
    extract = extract_fn or extract_ingredients_rules
    compute = compute_fn or compute_nutrition
    meals = plan.get("meals") or {}
    if not isinstance(meals, dict):
        meals = {}

    meal_nutrients: dict[str, dict[str, Any]] = {}
    totals = dict.fromkeys(NUTRIENT_KEYS, 0.0)
    coverage: dict[str, str] = {}

    for slot in MEAL_SLOTS:
        composition = _meal_composition(str(meals.get(slot) or ""), extract, compute)
        meal_nutrients[slot] = {"totals": composition["totals"], "coverage": composition["coverage"]}
        for key in NUTRIENT_KEYS:
            totals[key] += composition["totals"][key]
        for key, source in composition["coverage"].items():
            current = coverage.get(key)
            if current in (None, "unknown") and source not in (None, "unknown"):
                coverage[key] = source
            elif key not in coverage:
                coverage[key] = "unknown"

    enriched = dict(plan)
    enriched["meal_nutrients"] = meal_nutrients
    enriched["nutrient_totals"] = {k: round(v, 2) for k, v in totals.items()}
    enriched["nutrient_coverage"] = coverage
    logger.info(
        "Plan nutrients attached | sodium_mg=%.0f | potassium_mg=%.0f | phosphorus_mg=%.0f | coverage=%s",
        totals["sodium_mg"],
        totals["potassium_mg"],
        totals["phosphorus_mg"],
        {k: coverage.get(k, "unknown") for k in ("sodium_mg", "potassium_mg", "phosphorus_mg")},
    )
    return enriched


def reset_cache() -> None:
    """Clear the per-meal composition cache (tests, or after changing the food tables)."""
    _CACHE.clear()
