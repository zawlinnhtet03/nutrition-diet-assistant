"""Agent service facade."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nutrion.agents.orchestrator import AgentOrchestrator
from nutrion.agents.tools import make_macro_calculator_tool, make_retrieval_tool
from nutrion.agents.verifier import basic_verifier


def build_agent(
    qa_chain: Any | None,
    extract_ingredients_fn: Callable[[str], dict[str, Any]],
    compute_nutrition_fn: Callable[[Any], dict[str, Any]],
) -> AgentOrchestrator:
    tools: dict[str, Any] = {}
    if qa_chain is not None:
        tools["retrieval"] = make_retrieval_tool(qa_chain)
    tools["macro_calculator"] = make_macro_calculator_tool(
        extract_ingredients_fn, compute_nutrition_fn
    )
    return AgentOrchestrator(tools=tools, verifier=basic_verifier)


def run_agent(agent: AgentOrchestrator, query: str) -> dict[str, Any]:
    return agent.run(query)
