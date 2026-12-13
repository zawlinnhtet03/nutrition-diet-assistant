"""Compliance gate: hard rules, soft scores, justification, repair and abstain."""

from __future__ import annotations

import pytest

from nutrion import plan_nutrients
from nutrion.compliance import (
    DIET_EXCLUSIONS,
    evaluate,
    gate_plan,
    pick_meals,
    reference_targets,
    repair_plan,
    resolve_ceilings,
    source_trust,
    trust_score,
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


def test_get_plan_json_abstains_when_violation_cannot_be_repaired(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    # A computed sodium overload the repair loop cannot fix: swapping meals does not change the
    # already-measured totals, so the gate keeps failing and the planner must abstain.
    unrepairable = _reference_plan(
        nutrient_totals={"sodium_mg": 5000.0, "potassium_mg": 4000.0, "phosphorus_mg": 2000.0},
        nutrient_coverage={"sodium_mg": "fdc", "potassium_mg": "fdc", "phosphorus_mg": "fdc"},
    )
    monkeypatch.setattr(
        "nutrion.meal_planner._plan_from_provider", lambda prompt, model: (dict(unrepairable), "fake")
    )

    plan = get_plan_json(BASE_PROFILE)
    compliance = plan["compliance"]
    assert compliance["abstained"] is True
    assert plan["source"] == "deterministic_fallback"
    assert plan["calories"] == reference_targets(BASE_PROFILE)["calories"]
    assert any(failure["rule"] == "nutrient_ceiling" for failure in compliance["hard_failures"])
    assert "abstain_reason" in compliance


def test_get_plan_json_without_keys_still_passes_gate(monkeypatch):
    for key in ("GOOGLE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    plan = get_plan_json({**BASE_PROFILE, "Allergies": "peanuts"})
    assert plan["source"] == "deterministic_fallback"
    assert plan["compliance"]["passed"] is True
    assert plan["compliance"]["abstained"] is False
    assert "peanut" not in " ".join(plan["meals"].values()).lower()


# --- electrolyte ceilings / composition ---------------------------------------------------


def test_ckd_profile_tightens_sodium_and_respects_clinician_override():
    assert resolve_ceilings(BASE_PROFILE)["sodium_mg"] == 2300
    assert resolve_ceilings({**BASE_PROFILE, "CKD_Stage": "G3b"})["sodium_mg"] == 2000
    assert resolve_ceilings({**BASE_PROFILE, "Chronic_Disease": "CKD stage 4"})["sodium_mg"] == 2000

    overridden = resolve_ceilings({**BASE_PROFILE, "CKD_Stage": "G4", "Nutrient_Ceilings": {"sodium_mg": 1500, "potassium_mg": 2000}})
    assert overridden["sodium_mg"] == 1500
    assert overridden["potassium_mg"] == 2000


def test_computed_sodium_above_ceiling_is_a_hard_failure():
    plan = _reference_plan(
        nutrient_totals={"sodium_mg": 2600.0, "potassium_mg": 3000.0, "phosphorus_mg": 1100.0},
        nutrient_coverage={"sodium_mg": "fdc", "potassium_mg": "fdc", "phosphorus_mg": "fdc"},
    )
    report = evaluate(plan, BASE_PROFILE)
    assert any(f["rule"] == "nutrient_ceiling" and "sodium_mg" in f["detail"] for f in report["hard_failures"])


def test_unknown_coverage_skips_ceiling_instead_of_passing_silently():
    plan = _reference_plan(
        nutrient_totals={"sodium_mg": 0.0, "potassium_mg": 0.0, "phosphorus_mg": 0.0},
        nutrient_coverage={"sodium_mg": "unknown", "potassium_mg": "unknown", "phosphorus_mg": "unknown"},
    )
    report = evaluate(plan, BASE_PROFILE)
    assert report["passed"] is True
    assert [s["nutrient"] for s in report["skipped_ceilings"]] == ["sodium_mg"]


def test_nutrient_ceiling_repair_swaps_the_highest_contributor():
    fields = {**BASE_PROFILE, "CKD_Stage": "G3b"}
    plan = _reference_plan(
        nutrient_totals={"sodium_mg": 2400.0, "potassium_mg": 2500.0, "phosphorus_mg": 900.0},
        nutrient_coverage={"sodium_mg": "fdc", "potassium_mg": "fdc", "phosphorus_mg": "fdc"},
        meal_nutrients={
            "breakfast": {"totals": {"sodium_mg": 1200.0}, "coverage": {}},
            "lunch": {"totals": {"sodium_mg": 400.0}, "coverage": {}},
            "snack": {"totals": {"sodium_mg": 300.0}, "coverage": {}},
            "dinner": {"totals": {"sodium_mg": 500.0}, "coverage": {}},
        },
    )
    repaired, edits = repair_plan(plan, fields)

    assert repaired["meals"]["breakfast"] != plan["meals"]["breakfast"]
    assert any("breakfast" in edit and "sodium" in edit for edit in edits)
    assert "_nutrient_swaps" in repaired


def test_implausible_macros_are_replaced_by_the_grounded_reference():
    plan = _reference_plan(calories=500, protein_g=10, carbs_g=100, fats_g=5)
    repaired, edits = repair_plan(plan, BASE_PROFILE)
    reference = reference_targets(BASE_PROFILE)

    assert repaired["calories"] == reference["calories"]
    assert any("grounded reference" in edit for edit in edits)


# --- trust aggregation --------------------------------------------------------------------


def test_trust_score_takes_the_minimum_across_sources():
    assert source_trust("https://www.who.int/health-topics/nutrition") == 1.0
    assert source_trust("https://www.reddit.com/r/nutrition") == 0.2
    assert source_trust("https://unknown-blog.example/post") == 0.5
    assert trust_score([]) == 1.0
    assert trust_score(["https://www.who.int/x", "https://www.reddit.com/y"]) == 0.2


def test_trust_threshold_can_block_a_low_trust_plan():
    plan = _reference_plan(sources=["https://www.reddit.com/r/nutrition/comments/x"])
    strict = evaluate(plan, BASE_PROFILE, thresholds={"trust": 0.5})
    lenient = evaluate(plan, BASE_PROFILE)

    assert strict["trust"]["T"] == 0.2
    assert strict["passed"] is False
    assert lenient["passed"] is True
    assert evaluate(_reference_plan(sources=["https://kdigo.org/x"]), BASE_PROFILE, thresholds={"trust": 0.5})["passed"] is True


def test_reask_is_skipped_for_nutrient_only_failures(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    over_sodium = _reference_plan(
        nutrient_totals={"sodium_mg": 5000.0, "potassium_mg": 4000.0, "phosphorus_mg": 2000.0},
        nutrient_coverage={"sodium_mg": "fdc", "potassium_mg": "fdc", "phosphorus_mg": "fdc"},
    )
    calls = {"n": 0}

    def fake_provider(prompt, model):
        calls["n"] += 1
        return dict(over_sodium), "fake"

    monkeypatch.setattr("nutrion.meal_planner._plan_from_provider", fake_provider)

    plan = get_plan_json(BASE_PROFILE)
    assert calls["n"] == 1  # no re-ask: the model cannot see composition
    assert plan["compliance"]["abstained"] is True
    assert plan["compliance"]["fallback_gate_passed"] is True


def test_attach_plan_nutrients_aggregates_per_meal(monkeypatch):

    plan_nutrients.reset_cache()

    def fake_compute(items):
        sodium = sum(float(item.get("quantity", 0)) for item in items) * 10
        return {
            "totals": {"calories": 100.0, "sodium_mg": sodium, "potassium_mg": 500.0, "phosphorus_mg": 200.0},
            "coverage": {"calories": "fdc", "sodium_mg": "fdc", "potassium_mg": "fdc", "phosphorus_mg": "fdc"},
        }

    def fake_extract(text):
        return {"items": [{"name": "x", "quantity": len(text) % 5 + 1, "unit": "g"}]}

    plan = _reference_plan()
    enriched = plan_nutrients.attach_plan_nutrients(plan, extract_fn=fake_extract, compute_fn=fake_compute)

    assert set(enriched["meal_nutrients"]) == {"breakfast", "lunch", "snack", "dinner"}
    assert enriched["nutrient_totals"]["potassium_mg"] == 2000.0
    assert enriched["nutrient_coverage"]["potassium_mg"] == "fdc"
    # Cached: a second pass on the same meals does not recompute.
    again = plan_nutrients.attach_plan_nutrients(plan, extract_fn=fake_extract, compute_fn=fake_compute)
    assert again["nutrient_totals"] == enriched["nutrient_totals"]

