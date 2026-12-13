"""Personalized daily macro & meal planner (LLM with deterministic Mifflin-St Jeor fallback).

Every plan — LLM or deterministic — passes through the compliance gate in `nutrion.compliance`
(hard rules, soft scores, justification coverage, repair, abstain) before it is returned.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from nutrion.compliance import evaluate, gate_plan, pick_meals, reference_targets
from nutrion.config import get_logger, get_settings
from nutrion.plan_nutrients import attach_plan_nutrients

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

PROMPT_TMPL = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the task.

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
    """Grounded reference plan: Mifflin-St Jeor targets + exclusion-filtered meals."""
    reference = reference_targets(fields)
    return {
        "calories": reference["calories"],
        "protein_g": reference["protein_g"],
        "carbs_g": reference["carbs_g"],
        "fats_g": reference["fats_g"],
        "meals": pick_meals(fields),
        "source": "deterministic_fallback",
    }


def _build_prompt(fields: dict[str, Any], violations: str = "") -> str:
    instruction = (
        INSTRUCTION
        + " Ensure halal compliance when requested and strictly avoid listed allergens."
        + " If fat loss is the goal, set calories below maintenance."
    )
    if violations:
        instruction += f"\nYour previous answer violated these hard constraints: {violations}. Fix them."
    return PROMPT_TMPL.format(instruction=instruction, user_input=serialize_input(fields))


def _plan_from_provider(
    prompt: str, model: str | None
) -> tuple[dict[str, Any] | None, str | None]:
    """Tier 1: provider-agnostic LLM (Gemini / OpenRouter / OpenAI)."""
    settings = get_settings()
    if not (settings.openrouter_api_key or settings.google_api_key or settings.openai_api_key):
        return None, None
    try:
        from nutrion.rag.llm_model import get_llm, resolve_llm_provider

        provider = resolve_llm_provider()
        chosen_model = model or settings.plan_llm_model or settings.llm_model
        llm = get_llm(model_name=chosen_model, provider=provider)
        resp = llm.invoke(prompt)
        content = getattr(resp, "content", None) or str(resp)
        parsed = _extract_json(content)
        if parsed is None:
            logger.warning("LLM returned non-JSON plan output; falling back.")
        return parsed, provider
    except Exception as exc:
        logger.warning("Provider LLM plan generation failed: %s", exc)
        return None, None


def _plan_from_mistral(prompt: str, model: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """Tier 2: Mistral SDK (hosted API, not a fine-tune)."""
    settings = get_settings()
    if not settings.mistral_api_key:
        return None, None
    try:
        from mistralai import Mistral

        client = Mistral(api_key=settings.mistral_api_key)
        chosen = model or settings.mistral_model
        resp = client.chat.complete(
            model=chosen,
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_json(resp.choices[0].message.content), "mistral"
    except Exception as exc:
        logger.warning("Mistral plan generation failed: %s", exc)
        return None, None


def _should_audit_nutrients(fields: dict[str, Any]) -> bool:
    """Nutrient audit (USDA lookups per meal) is opt-in, or automatic for clinical profiles."""
    flag = os.getenv("NUTRION_NUTRIENT_AUDIT", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    profile = fields or {}
    if str(profile.get("CKD_Stage") or "").strip():
        return True
    chronic = str(profile.get("Chronic_Disease") or "").lower()
    return any(marker in chronic for marker in ("ckd", "kidney", "renal"))


def get_plan_json(
    fields: dict[str, Any],
    model: str | None = None,
    *,
    evidence: str = "",
    max_repair: int = 2,
) -> dict[str, Any]:
    """Return a daily nutrition plan JSON that has passed the compliance gate.

    Preference order: provider LLM -> Mistral SDK -> deterministic Mifflin-St Jeor.
    A candidate that still fails the gate after repair triggers an abstain: the deterministic
    plan is returned instead, with `compliance.abstained=True` and the blocking reasons.
    """
    start = time.perf_counter()
    prompt = _build_prompt(fields)
    prepare = attach_plan_nutrients if _should_audit_nutrients(fields) else None

    candidate, source = _plan_from_provider(prompt, model)
    if candidate is None:
        candidate, source = _plan_from_mistral(prompt, model)

    if candidate is not None:
        def _reask(_current: dict[str, Any], report: dict[str, Any]) -> dict[str, Any] | None:
            rules = {failure["rule"] for failure in report["hard_failures"]}
            if rules and rules <= {"nutrient_ceiling"}:
                # Composition, not wording: re-asking the model cannot help, it sees no numbers.
                return None
            violations = "; ".join(f"{f['rule']}: {f['detail']}" for f in report["hard_failures"])
            retry_prompt = _build_prompt(fields, violations=violations or "energy consistency")
            retry, _retry_source = _plan_from_provider(retry_prompt, model)
            if retry is None:
                retry, _retry_source = _plan_from_mistral(retry_prompt, model)
            return retry

        plan, report = gate_plan(
            candidate,
            fields,
            evidence=evidence,
            reask=_reask,
            max_steps=max_repair,
            prepare=prepare,
        )
        if report["passed"]:
            plan["source"] = source or "llm"
            plan["compliance"] = report
            logger.info(
                "Plan generated | provider=%s | calories=%s | repairs=%d | latency_ms=%.1f",
                plan["source"],
                plan.get("calories"),
                len(report["repairs"]),
                (time.perf_counter() - start) * 1000.0,
            )
            return plan

        fallback = _deterministic_plan(fields)
        fallback_plan = prepare(fallback) if prepare is not None else fallback
        fallback_report = evaluate(fallback_plan, fields, evidence=evidence)
        fallback_failures = [f["rule"] for f in fallback_report["hard_failures"]]
        reason = "Generated plan could not be repaired to satisfy hard constraints."
        if fallback_failures:
            reason += f" The deterministic plan also violates: {', '.join(sorted(set(fallback_failures)))}."
        fallback_plan["compliance"] = {
            **report,
            "abstained": True,
            "abstain_reason": reason,
            "fallback_gate_passed": fallback_report["passed"],
        }
        logger.warning(
            "Plan abstained | provider=%s | hard_failures=%s | fallback_passed=%s | latency_ms=%.1f",
            source,
            [failure["rule"] for failure in report["hard_failures"]],
            fallback_report["passed"],
            (time.perf_counter() - start) * 1000.0,
        )
        return fallback_plan

    plan = _deterministic_plan(fields)
    plan, report = gate_plan(plan, fields, evidence=evidence, max_steps=0, prepare=prepare)
    plan["compliance"] = report
    logger.info(
        "Plan generated | provider=deterministic_fallback | calories=%s | latency_ms=%.1f",
        plan.get("calories"),
        (time.perf_counter() - start) * 1000.0,
    )
    return plan
