"""Compliance gate: hard rules, soft scores, justification, repair and abstain."""

from __future__ import annotations

import pytest

from nutrion.compliance import (
    DIET_EXCLUSIONS,
    evaluate,
    gate_plan,
    pick_meals,
    reference_targets,
    repair_plan,
)
from nutrion.meal_planner import _deterministic_plan, get_plan_json

BASE_PROFILE = {
    "Age": 26,
    "Gender": "Male",
    "Height_cm": 176,
    "Weight_kg": 72,
    "Current_Goals": "Weight Loss",
    "Exercise_Frequency": "Moderately Active",
}


def _reference_plan(**overrides):
    plan = dict(_deterministic_plan(BASE_PROFILE))
    plan.update(overrides)
    return plan


def test_deterministic_plan_passes_gate_with_full_justification():
    plan = _reference_plan()
    report = evaluate(plan, BASE_PROFILE)

    assert report["passed"] is True
    assert report["hard_failures"] == []
    assert report["justification"]["J"] == 1.0
    # 4P + 4C + 9F stays within tolerance of the declared calories
    energy = plan["protein_g"] * 4 + plan["carbs_g"] * 4 + plan["fats_g"] * 9
    assert abs(energy - plan["calories"]) / plan["calories"] <= 0.10


@pytest.mark.parametrize(
    ("profile", "forbidden"),
    [
        ({"Allergies": "peanuts"}, ("peanut", "groundnut")),
        ({"Allergies": "dairy"}, ("yogurt", "milk", "cheese", "paneer")),
        ({"Dietary_Preferences": "vegan"}, ("chicken", "fish", "egg", "yogurt", "milk", "cheese")),
    ],
)
def test_deterministic_fallback_respects_profile_exclusions(profile, forbidden):
    fields = {**BASE_PROFILE, **profile}
    meals = pick_meals(fields)
    text = " ".join(meals.values()).lower()

    for term in forbidden:
        assert term not in text, f"{term!r} leaked into {meals}"
    assert set(meals) == {"breakfast", "lunch", "snack", "dinner"}
    # The fallback itself must satisfy the gate it advertises.
    assert evaluate(_deterministic_plan(fields), fields)["passed"] is True


def test_allergen_in_llm_plan_is_flagged_and_repaired():
    fields = {**BASE_PROFILE, "Allergies": "peanuts"}
    plan = _reference_plan(
        meals={
            "breakfast": "Peanut butter toast",
            "lunch": "Lentil curry with rice",
            "snack": "Roasted chickpeas",
            "dinner": "Vegetable curry with lentils",
        }
    )
    report = evaluate(plan, fields)
    assert report["passed"] is False
    assert any(f["rule"] == "allergen_absent" for f in report["hard_failures"])

    repaired, edits = repair_plan(plan, fields)
    assert "peanut" not in " ".join(repaired["meals"].values()).lower()
    assert edits
    assert evaluate(repaired, fields)["passed"] is True


def test_vegan_violation_is_hard_failure():
    fields = {**BASE_PROFILE, "Dietary_Preferences": "vegan"}
    plan = _reference_plan(
        meals={
            "breakfast": "Greek yogurt with berries",
            "lunch": "Grilled chicken with rice",
            "snack": "Apple slices",
            "dinner": "Vegetable curry with lentils",
        }
    )
    report = evaluate(plan, fields)
    assert any(f["rule"] == "diet_compliance" for f in report["hard_failures"])
    terms = dict(DIET_EXCLUSIONS)["vegan"]
    assert "chicken" in terms and "yogurt" in terms


def test_macro_energy_inconsistency_is_repaired_by_recomputing_carbs():
    plan = _reference_plan(calories=2000, protein_g=100, carbs_g=400, fats_g=50)
    report = evaluate(plan, BASE_PROFILE)
    assert any(f["rule"] == "macro_energy_consistency" for f in report["hard_failures"])

    repaired, edits = repair_plan(plan, BASE_PROFILE)
    energy = repaired["protein_g"] * 4 + repaired["carbs_g"] * 4 + repaired["fats_g"] * 9
    assert abs(energy - repaired["calories"]) / repaired["calories"] <= 0.10
    assert any("carbs" in edit for edit in edits)


def test_nutrient_ceiling_is_enforced_and_capped():
    plan = _reference_plan(sodium_mg=3000)
    report = evaluate(plan, BASE_PROFILE)
    assert any(f["rule"] == "nutrient_ceiling" for f in report["hard_failures"])

    repaired, _edits = repair_plan(plan, BASE_PROFILE)
    assert repaired["sodium_mg"] == 2300
    assert evaluate(repaired, BASE_PROFILE)["passed"] is True


def test_low_justification_blocks_the_gate():
    # Numbers far from the Mifflin-St Jeor reference are unverifiable claims -> J(a) < threshold.
    plan = _reference_plan(calories=500, protein_g=10, carbs_g=100, fats_g=5)
    report = evaluate(plan, BASE_PROFILE)
    assert report["justification"]["J"] < report["thresholds"]["justification"]
    assert report["passed"] is False


def test_gate_plan_reasks_model_then_accepts():
    fields = BASE_PROFILE
    bad = _reference_plan(calories=500, protein_g=10, carbs_g=100, fats_g=5)
    good = _reference_plan()
    calls = {"n": 0}

    def _reask(_current, _report):
        calls["n"] += 1
        return good

    plan, report = gate_plan(bad, fields, reask=_reask, max_steps=2)
    assert calls["n"] == 1
    assert report["passed"] is True
    assert report["iterations"] == 1
    assert plan["calories"] == good["calories"]


def test_get_plan_json_abstains_when_plan_cannot_be_repaired(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    unrepairable = _reference_plan(calories=500, protein_g=10, carbs_g=100, fats_g=5)
    monkeypatch.setattr(
        "nutrion.meal_planner._plan_from_provider", lambda prompt, model: (dict(unrepairable), "fake")
    )

    plan = get_plan_json(BASE_PROFILE)
    compliance = plan["compliance"]
    assert compliance["abstained"] is True
    assert plan["source"] == "deterministic_fallback"
    assert plan["calories"] == reference_targets(BASE_PROFILE)["calories"]
    assert "abstain_reason" in compliance


def test_get_plan_json_without_keys_still_passes_gate(monkeypatch):
    for key in ("GOOGLE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    plan = get_plan_json({**BASE_PROFILE, "Allergies": "peanuts"})
    assert plan["source"] == "deterministic_fallback"
    assert plan["compliance"]["passed"] is True
    assert plan["compliance"]["abstained"] is False
    assert "peanut" not in " ".join(plan["meals"].values()).lower()
