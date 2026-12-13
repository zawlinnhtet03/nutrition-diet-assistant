"""Regression tests for meal planner, agent orchestrator, and Food-101 vision artifact."""

from __future__ import annotations

import pytest
from PIL import Image

from nutrion.agents.orchestrator import AgentOrchestrator
from nutrion.agents.tools import make_macro_calculator_tool
from nutrion.agents.verifier import basic_verifier
from nutrion.meal_planner import get_plan_json
from nutrion.nutrition import compute_nutrition, extract_ingredients_free_text


def test_meal_planner_deterministic_fallback(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    plan = get_plan_json(
        {
            "Age": 26,
            "Gender": "Male",
            "Height_cm": 176,
            "Weight_kg": 72,
            "Current_Goals": "Weight Loss",
            "Exercise_Frequency": "Moderately Active",
        }
    )
    assert plan["source"] == "deterministic_fallback"
    assert plan["calories"] >= 1200
    assert plan["protein_g"] == round(1.6 * 72)
    assert set(plan["meals"].keys()) == {"breakfast", "lunch", "snack", "dinner"}


def test_agent_macro_routing_and_medical_verifier(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("FDC_API_KEY", raising=False)

    agent = AgentOrchestrator(
        tools={
            "macro_calculator": make_macro_calculator_tool(
                extract_ingredients_free_text, compute_nutrition
            )
        },
        verifier=basic_verifier,
    )
    out = agent.run("Calculate calories for 150g chicken and 1 cup rice")
    assert "Estimated nutrition" in out["answer"]
    assert any(step.get("type") == "action" and step.get("tool") == "macro_calculator" for step in out["trace"])

    ver = basic_verifier("You should take medication to cure this disease.", [])
    assert ver["ok"] is False
    assert "healthcare professional" in ver["fallback"]


def test_food101_vision_artifact_loads_and_predicts():
    torch = pytest.importorskip("torch")
    assert torch is not None

    from nutrion.vision import NutriNetVision

    vision = NutriNetVision()
    diag = vision.diagnostics()
    assert len(vision.class_names) == 101
    assert diag["weight_overlap"] > 0.9, f"Unexpected weight overlap: {diag}"
    assert diag["suspect_weights"] is False

    img = Image.new("RGB", (224, 224), color=(200, 120, 60))
    label, conf = vision.classify_food(img)
    assert label in vision.class_names
    assert 0.0 <= conf <= 1.0
