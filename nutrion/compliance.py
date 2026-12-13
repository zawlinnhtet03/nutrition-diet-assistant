"""Guideline compliance gate for generated plans.

Implements the acceptance gate described in the Nutrion-VLM paper (S3.2.2-S3.2.6) in a form
that works with free-text meal plans:

    hard rules     r_i(s, a) in {0, 1}      -- non-negotiable constraints
    soft rules     sigma_i(s, a) in [0, 1]  -- weighted preferences / goal alignment
    justification  J(a)                     -- share of claims traceable to a grounded source
    gate           G(a) = 1 iff all hard rules hold and S_soft >= tau_soft and J >= tau_just
    repair         greedy minimal edit: replace only offending components, up to K steps
    abstain        caller falls back to the deterministic plan when G(a) stays 0

The engine is data-driven (tables below), so adding an allergen, diet or meal option never
requires touching the gate logic.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from nutrion.config import get_logger
from nutrion.nutrition import calculate_bmr, calculate_tdee

logger = get_logger("nutrion.compliance")

MEAL_SLOTS = ("breakfast", "lunch", "snack", "dinner")

# Allergen -> text terms that violate it. Matched on word boundaries with optional plural.
ALLERGEN_TERMS: dict[str, tuple[str, ...]] = {
    "peanuts": ("peanut", "groundnut"),
    "tree_nuts": ("almond", "cashew", "walnut", "pistachio", "hazelnut", "pecan", "nut"),
    "dairy": ("milk", "cheese", "yogurt", "yoghurt", "butter", "cream", "paneer", "ghee"),
    "eggs": ("egg",),
    "fish": ("fish", "salmon", "tuna", "cod", "sardine", "tilapia", "mackerel"),
    "shellfish": ("shrimp", "prawn", "crab", "lobster", "mussel", "oyster", "squid"),
    "soy": ("soy", "tofu", "tempeh", "edamame"),
    "gluten": ("wheat", "bread", "pasta", "barley", "couscous", "roti", "noodle"),
    "sesame": ("sesame", "tahini"),
}

# Dietary pattern -> text terms that violate it.
DIET_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "vegan": (
        "meat", "chicken", "beef", "pork", "lamb", "mutton", "fish", "shrimp", "prawn",
        "egg", "milk", "cheese", "yogurt", "yoghurt", "butter", "cream", "paneer", "ghee",
        "honey",
    ),
    "vegetarian": ("meat", "chicken", "beef", "pork", "lamb", "mutton", "fish", "shrimp", "prawn"),
    "halal": ("pork", "bacon", "ham", "lard", "wine", "beer", "alcohol", "rum"),
    "lactose-free": ("milk", "cheese", "yogurt", "yoghurt", "butter", "cream", "paneer", "ghee"),
    "gluten-free": ("wheat", "bread", "pasta", "barley", "couscous", "roti", "noodle"),
    "nut-free": ("peanut", "almond", "cashew", "walnut", "pistachio", "hazelnut", "pecan", "nut"),
}
DIET_ALIASES = {
    "dairy-free": "lactose-free",
    "lactose free": "lactose-free",
    "gluten free": "gluten-free",
    "nut free": "nut-free",
    "plant-based": "vegan",
    "plant based": "vegan",
}

# Tag buckets used to filter the curated meal bank.
DIET_TAGS: dict[str, frozenset[str]] = {
    "vegan": frozenset({"meat", "fish", "dairy", "egg"}),
    "vegetarian": frozenset({"meat", "fish"}),
    "halal": frozenset({"pork"}),
    "lactose-free": frozenset({"dairy"}),
    "gluten-free": frozenset({"gluten"}),
    "nut-free": frozenset({"nuts"}),
    "soy-free": frozenset({"soy"}),
}
ALLERGEN_TAGS: dict[str, frozenset[str]] = {
    "peanuts": frozenset({"nuts"}),
    "tree_nuts": frozenset({"nuts"}),
    "dairy": frozenset({"dairy"}),
    "eggs": frozenset({"egg"}),
    "fish": frozenset({"fish"}),
    "shellfish": frozenset({"fish"}),
    "soy": frozenset({"soy"}),
    "gluten": frozenset({"gluten"}),
}

# Curated, diet-tagged options used by the deterministic planner and by text repair.
MEAL_BANK: dict[str, tuple[tuple[str, frozenset[str]], ...]] = {
    "breakfast": (
        ("Oats with banana and peanut butter", frozenset({"gluten", "nuts"})),
        ("Millet porridge with roasted pumpkin", frozenset()),
        ("Tofu scramble with spinach and rice", frozenset({"soy"})),
        ("Greek yogurt with berries", frozenset({"dairy"})),
        ("Egg omelette with tomato and rice", frozenset({"egg"})),
        ("Steamed rice with grilled fish and greens", frozenset({"fish"})),
    ),
    "lunch": (
        ("Grilled chicken with brown rice and broccoli", frozenset({"meat"})),
        ("Lentil curry with rice and spinach", frozenset()),
        ("Steamed fish with rice and stir-fried greens", frozenset({"fish"})),
        ("Tofu and vegetable stir-fry with quinoa", frozenset({"soy"})),
        ("Chickpea salad with olive oil and lemon", frozenset()),
    ),
    "snack": (
        ("Handful of mixed nuts", frozenset({"nuts"})),
        ("Apple slices with peanut butter", frozenset({"nuts"})),
        ("Soy yogurt with chia seeds", frozenset({"soy"})),
        ("Roasted chickpeas", frozenset()),
        ("Rice cakes with avocado", frozenset()),
    ),
    "dinner": (
        ("Baked fish with sweet potato and salad", frozenset({"fish"})),
        ("Chicken soup with vegetables and rice", frozenset({"meat"})),
        ("Vegetable curry with lentils and rice", frozenset()),
        ("Tempeh bowl with brown rice and greens", frozenset({"soy"})),
        ("Paneer with vegetables and millet", frozenset({"dairy"})),
    ),
}

# Conservative, guideline-consistent defaults; override per profile via `Nutrient_Ceilings`.
DEFAULT_CEILINGS: dict[str, float] = {"sodium_mg": 2300.0}

# KDIGO 2024 tightens sodium for CKD (<2 g/day). Potassium and phosphorus are *individualized*
# in the guideline, so they are only enforced when a clinician supplies them through
# `Nutrient_Ceilings` — this module never invents clinical caps.
CKD_CEILINGS: dict[str, float] = {"sodium_mg": 2000.0}
CKD_MARKERS: tuple[str, ...] = ("ckd", "chronic kidney", "kidney", "renal")

# T(a) trust aggregation: most-trusted-first table, matched as a substring of the source string.
SOURCE_TRUST: tuple[tuple[str, float], ...] = (
    ("kdigo.org", 1.0),
    ("who.int", 1.0),
    ("fao.org", 1.0),
    ("usda.gov", 1.0),
    ("nal.usda.gov", 1.0),
    ("hsph.harvard.edu", 0.9),
    ("nih.gov", 0.9),
    ("ncbi.nlm.nih.gov", 0.9),
    ("nhs.uk", 0.85),
    ("mayoclinic.org", 0.8),
    ("wikipedia.org", 0.4),
    ("reddit.com", 0.2),
    ("quora.com", 0.2),
)
DEFAULT_SOURCE_TRUST = 0.5

DEFAULT_THRESHOLDS: dict[str, float] = {"soft": 0.6, "justification": 0.75, "trust": 0.0}

SOFT_WEIGHTS: dict[str, float] = {
    "calorie_alignment": 0.30,
    "protein_alignment": 0.25,
    "macro_ratios": 0.25,
    "cuisine_match": 0.10,
    "meal_variety": 0.10,
}

MACRO_ENERGY_TOLERANCE = 0.10  # |4P + 4C + 9F - kcal| / kcal


# Terms that are only a violation when NOT preceded by these words
# (e.g. "peanut butter" is a nut product, not a dairy product).
FALSE_FRIEND_PREFIXES: dict[str, tuple[str, ...]] = {
    "butter": ("peanut", "almond", "cashew", "cocoa", "shea"),
    "cream": ("ice", "coconut"),
    "milk": ("coconut", "soy", "almond", "oat", "rice"),
}


def _as_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _contains(text: str, term: str) -> bool:
    guard = FALSE_FRIEND_PREFIXES.get(term, ())
    for match in re.finditer(rf"\b{re.escape(term)}(?:s|es)?\b", text, flags=re.IGNORECASE):
        before = text[: match.start()].rstrip().lower()
        if not any(before.endswith(word) for word in guard):
            return True
    return False


def _norm_list(value: Any) -> list[str]:
    if isinstance(value, str):
        raw = re.split(r"[,;/]| and ", value)
    elif isinstance(value, list | tuple | set):
        raw = list(value)
    else:
        return []
    return [str(item).strip().lower() for item in raw if str(item).strip()]


def _normalize_diets(items: list[str]) -> set[str]:
    diets: set[str] = set()
    for item in items:
        key = DIET_ALIASES.get(item, item)
        if key in DIET_EXCLUSIONS or key in DIET_TAGS:
            diets.add(key)
    return diets


def resolve_ceilings(fields: dict[str, Any]) -> dict[str, float]:
    """Ceilings for this profile: population default -> CKD tightening -> clinician overrides."""
    f = fields or {}
    ceilings = dict(DEFAULT_CEILINGS)
    stage = str(f.get("CKD_Stage") or "").strip()
    chronic = str(f.get("Chronic_Disease") or "").lower()
    if stage or any(marker in chronic for marker in CKD_MARKERS):
        ceilings.update(CKD_CEILINGS)
    custom = f.get("Nutrient_Ceilings") or {}
    if isinstance(custom, dict):
        for key, value in custom.items():
            amount = _as_float(value)
            if amount is not None:
                ceilings[key] = amount
    return ceilings


def source_trust(source: str) -> float:
    """Trust weight T(d) for one cited source, matched against the SOURCE_TRUST table."""
    text = str(source or "").lower()
    for domain, score in SOURCE_TRUST:
        if domain in text:
            return score
    return DEFAULT_SOURCE_TRUST


def trust_score(sources: Any) -> float:
    """T(a) = min trust across the cited sources; 1.0 when the answer cites nothing."""
    if isinstance(sources, str):
        sources = [sources]
    scores = [source_trust(str(item)) for item in (sources or []) if str(item).strip()]
    return min(scores) if scores else 1.0


def _nutrient_value(plan: dict[str, Any], nutrient: str) -> tuple[float | None, str]:
    """Resolve a nutrient from the computed audit first, then from a declared field."""
    totals = plan.get("nutrient_totals") or {}
    coverage = plan.get("nutrient_coverage") or {}
    if isinstance(totals, dict) and nutrient in totals:
        source = str(coverage.get(nutrient) or "computed")
        if source == "unknown":
            return None, "unknown"
        return _as_float(totals.get(nutrient)), source
    value = _as_float(plan.get(nutrient))
    if value is None:
        return None, "absent"
    return value, "declared"


def profile_context(fields: dict[str, Any]) -> dict[str, Any]:
    """Turn a raw profile form into the state s_t used by the rules."""
    allergies = _norm_list((fields or {}).get("Allergies")) or _norm_list((fields or {}).get("Allergy"))
    allergies = ["none"] if allergies == ["none"] else allergies
    diets = _normalize_diets(_norm_list((fields or {}).get("Dietary_Preferences")))
    return {
        "allergies": [a for a in allergies if a != "none"],
        "diets": diets,
        "goal": str((fields or {}).get("Current_Goals") or "Maintenance"),
        "cuisine": str((fields or {}).get("Preferred_Cuisine") or "").strip().lower(),
        "weight_kg": _as_float((fields or {}).get("Weight_kg")),
        "ceilings": resolve_ceilings(fields),
    }


def reference_targets(fields: dict[str, Any]) -> dict[str, Any]:
    """Deterministic, reproducible targets (Mifflin-St Jeor) used as the grounded reference."""
    f = dict(fields or {})
    weight = _as_float(f.get("Weight_kg"), 70.0) or 70.0
    height = _as_float(f.get("Height_cm"), 170.0) or 170.0
    age = _as_float(f.get("Age"), 25.0) or 25.0
    gender = str(f.get("Gender") or "male")
    goal = str(f.get("Current_Goals") or "Maintenance").lower()
    activity = str(f.get("Exercise_Frequency") or "moderately_active").replace(" ", "_").lower()

    bmr = calculate_bmr(weight, height, age, gender)
    tdee = calculate_tdee(bmr, activity)
    if "loss" in goal:
        calories = max(1200.0, tdee - 400.0)
    elif "gain" in goal:
        calories = tdee + 250.0
    else:
        calories = tdee

    protein_per_kg = 1.8 if "gain" in goal else 1.6
    protein_g = round(protein_per_kg * weight)
    fat_g = round(0.8 * weight)
    carbs_g = max(0, round((calories - (protein_g * 4 + fat_g * 9)) / 4.0))
    # Keep declared energy and macro energy consistent even when the protein floor eats the budget.
    calories = round(protein_g * 4 + carbs_g * 4 + fat_g * 9) if carbs_g == 0 else round(calories)
    return {
        "bmr": round(bmr, 1),
        "tdee": round(tdee, 1),
        "calories": int(calories),
        "protein_g": int(protein_g),
        "carbs_g": int(carbs_g),
        "fats_g": int(fat_g),
    }


def _blocked_tags(ctx: dict[str, Any]) -> set[str]:
    blocked: set[str] = set()
    for diet in ctx["diets"]:
        blocked |= DIET_TAGS.get(diet, frozenset())
    for allergy in ctx["allergies"]:
        blocked |= ALLERGEN_TAGS.get(allergy, frozenset())
    return blocked


def bank_options(ctx: dict[str, Any], slot: str) -> list[str]:
    """Compliant bank options for one slot, cuisine-preferred when a cuisine is requested."""
    blocked = _blocked_tags(ctx)
    options = [text for text, tags in MEAL_BANK[slot] if not (tags & blocked)]
    options = options or [text for text, _tags in MEAL_BANK[slot]]
    cuisine = ctx.get("cuisine") or ""
    if cuisine:
        preferred = [text for text in options if cuisine in text.lower()]
        options = preferred or options
    return options


def pick_meals(fields: dict[str, Any], ctx: dict[str, Any] | None = None) -> dict[str, str]:
    """Choose one bank option per slot that satisfies the profile's exclusions."""
    ctx = ctx or profile_context(fields)
    return {slot: bank_options(ctx, slot)[0] for slot in MEAL_SLOTS}


def _plan_number(plan: dict[str, Any], key: str) -> float | None:
    return _as_float(plan.get(key))


def _meal_text(plan: dict[str, Any]) -> str:
    meals = plan.get("meals") or {}
    if not isinstance(meals, dict):
        return str(meals)
    return " | ".join(str(meals.get(slot) or "") for slot in MEAL_SLOTS)


def hard_rules(plan: dict[str, Any], ctx: dict[str, Any], reference: dict[str, Any]) -> list[dict[str, str]]:
    """Executable predicates r_i(s, a). Empty list means every hard constraint holds."""
    failures: list[dict[str, str]] = []
    text = _meal_text(plan)

    for allergy in ctx["allergies"]:
        terms = ALLERGEN_TERMS.get(allergy, (allergy,))
        hits = sorted({term for term in terms if _contains(text, term)})
        if hits:
            failures.append(
                {"rule": "allergen_absent", "detail": f"{allergy} avoided: {', '.join(hits)}"}
            )

    for diet in sorted(ctx["diets"]):
        hits = sorted({term for term in DIET_EXCLUSIONS.get(diet, ()) if _contains(text, term)})
        if hits:
            failures.append(
                {"rule": "diet_compliance", "detail": f"{diet} violated: {', '.join(hits)}"}
            )

    calories = _plan_number(plan, "calories")
    protein = _plan_number(plan, "protein_g")
    carbs = _plan_number(plan, "carbs_g")
    fats = _plan_number(plan, "fats_g")
    for name, value in (("calories", calories), ("protein_g", protein), ("carbs_g", carbs), ("fats_g", fats)):
        if value is None or value <= 0:
            failures.append({"rule": "macros_positive", "detail": f"{name} must be a positive number"})

    if calories and protein is not None and carbs is not None and fats is not None and calories > 0:
        energy = protein * 4 + carbs * 4 + fats * 9
        drift = abs(energy - calories) / calories
        if drift > MACRO_ENERGY_TOLERANCE:
            failures.append(
                {
                    "rule": "macro_energy_consistency",
                    "detail": f"4P+4C+9F={energy:.0f} kcal vs declared {calories:.0f} kcal",
                }
            )

    meals = plan.get("meals") or {}
    if not isinstance(meals, dict):
        failures.append({"rule": "meals_complete", "detail": "meals must be an object"})
    else:
        missing = [slot for slot in MEAL_SLOTS if not str(meals.get(slot) or "").strip()]
        if missing:
            failures.append({"rule": "meals_complete", "detail": f"missing: {', '.join(missing)}"})

    return failures


def ceiling_checks(
    plan: dict[str, Any], ctx: dict[str, Any]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Electrolyte ceilings: (violations, skipped).

    A nutrient with no composition data (`coverage == "unknown"`) is *skipped*, never treated as
    zero intake — otherwise a local-fallback plan would silently pass a sodium cap.
    """
    failures: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for nutrient, ceiling in ctx["ceilings"].items():
        value, source = _nutrient_value(plan, nutrient)
        if value is None:
            skipped.append(
                {"nutrient": nutrient, "reason": f"no composition data ({source})", "ceiling": str(ceiling)}
            )
        elif value > ceiling:
            failures.append(
                {
                    "rule": "nutrient_ceiling",
                    "detail": f"{nutrient}={value:.0f} ({source}) > {ceiling:.0f}",
                }
            )
    return failures, skipped


def soft_scores(plan: dict[str, Any], ctx: dict[str, Any], reference: dict[str, Any]) -> dict[str, float]:
    """Weighted soft predicates sigma_i(s, a) in [0, 1]."""
    scores: dict[str, float] = {}
    calories = _plan_number(plan, "calories")
    protein = _plan_number(plan, "protein_g")
    carbs = _plan_number(plan, "carbs_g")
    fats = _plan_number(plan, "fats_g")

    def _band(actual: float | None, target: float, inner: float, outer: float) -> float:
        if not actual or target <= 0:
            return 0.0
        drift = abs(actual - target) / target
        if drift <= inner:
            return 1.0
        if drift >= outer:
            return 0.0
        return 1.0 - (drift - inner) / (outer - inner)

    scores["calorie_alignment"] = _band(calories, float(reference["calories"]), 0.05, 0.25)
    protein_target = ctx["weight_kg"] * (1.8 if "gain" in ctx["goal"].lower() else 1.6) if ctx["weight_kg"] else float(reference["protein_g"])
    scores["protein_alignment"] = _band(protein, protein_target, 0.20, 0.50)

    in_band = 0
    if calories and protein is not None and carbs is not None and fats is not None:
        shares = ((protein, 4, 0.10, 0.35), (fats, 9, 0.20, 0.35), (carbs, 4, 0.35, 0.65))
        for grams, kcal_per_g, low, high in shares:
            share = grams * kcal_per_g / calories
            in_band += int(low <= share <= high)
    scores["macro_ratios"] = in_band / 3.0

    text = _meal_text(plan).lower()
    cuisine = ctx["cuisine"]
    scores["cuisine_match"] = 1.0 if not cuisine else (1.0 if cuisine in text else 0.0)

    meals = plan.get("meals") or {}
    values = [str(meals.get(slot) or "") for slot in MEAL_SLOTS] if isinstance(meals, dict) else []
    scores["meal_variety"] = len({value for value in values if value}) / len(MEAL_SLOTS)
    return scores


def _plausibility_checks(plan: dict[str, Any], ctx: dict[str, Any], reference: dict[str, Any]) -> dict[str, bool]:
    """Bands implied by the grounded computation; a claim outside them is not justified."""
    weight = float(ctx.get("weight_kg") or 70.0)
    bmr = float(reference.get("bmr") or 0.0)
    tdee = float(reference.get("tdee") or 0.0)
    calories = _plan_number(plan, "calories")
    protein = _plan_number(plan, "protein_g")
    carbs = _plan_number(plan, "carbs_g")
    fats = _plan_number(plan, "fats_g")
    return {
        "calories": bool(calories) and 0.85 * bmr <= float(calories) <= 1.6 * tdee,
        "protein_g": protein is not None and 0.6 * weight <= protein <= 3.0 * weight,
        "fats_g": fats is not None and 0.4 * weight <= fats <= 1.6 * weight,
        "carbs_g": carbs is not None and 0.0 <= carbs <= max(50.0, 6.0 * weight),
    }


def justification_coverage(
    plan: dict[str, Any],
    ctx: dict[str, Any],
    reference: dict[str, Any],
    evidence: str = "",
) -> tuple[float, list[str]]:
    """J(a): share of claims traceable to a grounded source.

    A numeric claim is supported when it is *derivable* from the grounded computation —
    i.e. it sits inside a defensible physiological band implied by Mifflin-St Jeor BMR/TDEE
    and body weight — rather than being an invented figure. Meal claims are additionally
    supported when their text overlaps supplied evidence (retrieved KB context).
    """
    claims: list[tuple[str, bool]] = list(_plausibility_checks(plan, ctx, reference).items())

    evidence_tokens = {token for token in re.findall(r"[a-z]{4,}", (evidence or "").lower())}
    if evidence_tokens:
        meals = plan.get("meals") or {}
        if not isinstance(meals, dict):
            meals = {}
        for slot in MEAL_SLOTS:
            text = str(meals.get(slot) or "").lower()
            tokens = {token for token in re.findall(r"[a-z]{4,}", text)}
            claims.append((slot, bool(tokens & evidence_tokens)))

    unsupported = [name for name, supported in claims if not supported]
    return (sum(1 for _name, supported in claims if supported) / len(claims), unsupported)


def evaluate(
    plan: dict[str, Any],
    fields: dict[str, Any],
    *,
    evidence: str = "",
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Full gate evaluation G(a) with the paper's components."""
    ctx = profile_context(fields)
    reference = reference_targets(fields)
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    failures = hard_rules(plan, ctx, reference)
    ceiling_failures, skipped_ceilings = ceiling_checks(plan, ctx)
    failures.extend(ceiling_failures)
    soft = soft_scores(plan, ctx, reference)
    soft_aggregate = sum(SOFT_WEIGHTS[name] * score for name, score in soft.items())
    justification, unsupported = justification_coverage(plan, ctx, reference, evidence)

    sources = plan.get("sources") or []
    if isinstance(sources, str):
        sources = [sources]
    trust = trust_score(sources)

    passed = (
        not failures
        and soft_aggregate >= limits["soft"]
        and justification >= limits["justification"]
        and trust >= limits["trust"]
    )
    report = {
        "passed": passed,
        "hard_failures": failures,
        "soft": {"S_soft": round(soft_aggregate, 3), "components": {k: round(v, 3) for k, v in soft.items()}},
        "justification": {"J": round(justification, 3), "unsupported": unsupported},
        "trust": {"T": round(trust, 3), "n_sources": len(sources)},
        "skipped_ceilings": skipped_ceilings,
        "thresholds": limits,
        "reference": reference,
        "iterations": 0,
        "repairs": [],
        "abstained": False,
    }
    logger.info(
        "Compliance gate | passed=%s | hard_failures=%d | S_soft=%.2f | J=%.2f | T=%.2f | skipped_ceilings=%d",
        passed,
        len(failures),
        soft_aggregate,
        justification,
        trust,
        len(skipped_ceilings),
    )
    return report


def repair_plan(plan: dict[str, Any], fields: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Greedy minimal-edit repair: only offending components are replaced or recomputed."""
    repaired = dict(plan or {})
    ctx = profile_context(fields)
    reference = reference_targets(fields)
    edits: list[str] = []
    bank_meals = pick_meals(fields, ctx)

    meals = dict((repaired.get("meals") or {}) if isinstance(repaired.get("meals"), dict) else {})
    for slot in MEAL_SLOTS:
        text = str(meals.get(slot) or "")
        offending = bool(
            not text.strip()
            or any(_contains(text, term) for allergy in ctx["allergies"] for term in ALLERGEN_TERMS.get(allergy, (allergy,)))
            or any(_contains(text, term) for diet in ctx["diets"] for term in DIET_EXCLUSIONS.get(diet, ()))
        )
        if offending:
            meals[slot] = bank_meals[slot]
            edits.append(f"{slot}: replaced with a compliant option")
    repaired["meals"] = {slot: meals.get(slot, "") for slot in MEAL_SLOTS}

    calories = _plan_number(repaired, "calories")
    protein = _plan_number(repaired, "protein_g")
    carbs = _plan_number(repaired, "carbs_g")
    fats = _plan_number(repaired, "fats_g")
    if calories is None or protein is None or carbs is None or fats is None or not calories:
        repaired.update(
            {
                "calories": reference["calories"],
                "protein_g": reference["protein_g"],
                "carbs_g": reference["carbs_g"],
                "fats_g": reference["fats_g"],
            }
        )
        edits.append("macros: restored from the deterministic reference")
    else:
        energy = protein * 4 + carbs * 4 + fats * 9
        if abs(energy - calories) / calories > MACRO_ENERGY_TOLERANCE:
            reconciled = max(0, round((calories - (protein * 4 + fats * 9)) / 4))
            repaired["carbs_g"] = reconciled
            if reconciled == 0:
                repaired["calories"] = round(protein * 4 + fats * 9)
            edits.append("macros: carbs recomputed to reconcile energy")

    implausible = [name for name, ok in _plausibility_checks(repaired, ctx, reference).items() if not ok]
    if implausible:
        repaired.update(
            {
                "calories": reference["calories"],
                "protein_g": reference["protein_g"],
                "carbs_g": reference["carbs_g"],
                "fats_g": reference["fats_g"],
            }
        )
        edits.append(f"macros: replaced with the grounded reference (implausible: {', '.join(implausible)})")

    for nutrient, ceiling in ctx["ceilings"].items():
        value, source = _nutrient_value(repaired, nutrient)
        if value is None or value <= ceiling:
            continue
        if source == "declared":
            repaired[nutrient] = ceiling
            edits.append(f"{nutrient}: capped at {ceiling:.0f}")
            continue
        swapped = _swap_highest_contributor(repaired, ctx, nutrient)
        if swapped:
            edits.append(swapped)

    if edits:
        logger.info("Compliance repair | edits=%d | %s", len(edits), edits)
    return repaired, edits


def _swap_highest_contributor(plan: dict[str, Any], ctx: dict[str, Any], nutrient: str) -> str | None:
    """Replace the meal contributing most of `nutrient` with a compliant bank alternative."""
    meals = plan.get("meals") or {}
    if not isinstance(meals, dict):
        return None
    per_meal = plan.get("meal_nutrients") or {}
    swapped: list[str] = plan.setdefault("_nutrient_swaps", [])
    ranked = sorted(
        MEAL_SLOTS,
        key=lambda slot: float(((per_meal.get(slot) or {}).get("totals") or {}).get(nutrient) or 0.0),
        reverse=True,
    )
    label = nutrient.replace("_mg", "")
    for slot in ranked:
        if f"{nutrient}:{slot}" in swapped:
            continue
        current = str(meals.get(slot) or "")
        replacement = next((text for text in bank_options(ctx, slot) if text != current), None)
        if replacement:
            meals[slot] = replacement
            plan["meals"] = meals
            swapped.append(f"{nutrient}:{slot}")
            return f"{nutrient}: {slot} swapped for a lower-{label} option"
    return None


def gate_plan(
    plan: dict[str, Any],
    fields: dict[str, Any],
    *,
    evidence: str = "",
    reask: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any] | None] | None = None,
    max_steps: int = 2,
    prepare: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate, repair (and optionally re-ask the model) until G(a) holds or steps run out.

    `prepare` is where composition gets attached (e.g. `plan_nutrients.attach_plan_nutrients`);
    it runs again after every repair so ceilings are always checked against fresh numbers.
    """
    current = prepare(dict(plan or {})) if prepare else dict(plan or {})
    report = evaluate(current, fields, evidence=evidence)
    steps = 0
    repairs: list[str] = []

    while not report["passed"] and steps < max_steps:
        steps += 1
        if reask is not None:
            try:
                candidate = reask(current, report)
            except Exception as exc:  # a failed re-ask must never break plan generation
                logger.warning("Compliance re-ask failed: %s", exc)
                candidate = None
            if isinstance(candidate, dict) and candidate:
                current = candidate
                repairs.append("re-asked the model with the violated rules")
        current, edits = repair_plan(current, fields)
        repairs.extend(edits)
        if prepare is not None:
            current = prepare(current)
        report = evaluate(current, fields, evidence=evidence)

    report["iterations"] = steps
    report["repairs"] = repairs
    current.pop("_nutrient_swaps", None)
    return current, report
