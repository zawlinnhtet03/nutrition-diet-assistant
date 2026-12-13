"""Minimal plan-act-verify agent orchestrator for nutrition queries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nutrion.config import get_logger

logger = get_logger("nutrion.agents.orchestrator")


class AgentToolError(Exception):
    pass


class AgentOrchestrator:
    def __init__(self, tools: dict[str, Callable[..., Any]], verifier: Callable[..., dict[str, Any]] | None = None):
        self.tools = tools
        self.verifier = verifier

    @staticmethod
    def _is_burmese(text: str) -> bool:
        return any(0x1000 <= ord(ch) <= 0x109F or 0xAA60 <= ord(ch) <= 0xAA7F for ch in (text or ""))

    def plan(self, query: str) -> list[dict[str, Any]]:
        q = (query or "").lower()
        is_mm = self._is_burmese(query or "")

        en_nutrition_terms = ("calorie", "calories", "protein", "carb", "fat", "fiber", "macro")
        en_quant_terms = (
            "how much", "how many", "per 100g", "per serving",
            "estimate", "calculate", "under", "at least", ">=", "<=", "g ",
        )
        mm_nutrition_terms = ("ကယ်လိုရီ", "ပရိုတင်း", "ကာဗိုဟိုက်ဒရိတ်", "အဆီ", "မက်ခရို", "အာဟာရ")
        mm_action_terms = ("တွက်", "တွက်ချက်", "ခန့်မှန်း", "ရအောင်", "အောက်", "အနည်းဆုံး", "စံထားချက်", "ပန်းတိုင်")
        mm_meal_terms = ("ဟင်း", "မီနူး", "အကြံပြု", "နံနက်စာ", "နေ့လည်စာ", "ညစာ", "အစားအသောက်")

        wants_macros = False
        if any(w in q for w in en_nutrition_terms) and (
            any(w in q for w in en_quant_terms) or any(ch.isdigit() for ch in q)
        ):
            wants_macros = True
        if (
            is_mm
            and (any(w in q for w in mm_nutrition_terms) or any(w in q for w in mm_meal_terms))
            and (any(w in q for w in mm_action_terms) or any(ch.isdigit() for ch in q))
        ):
            wants_macros = True

        if wants_macros:
            return [{"tool": "macro_calculator", "input": {"query": query}}]
        return [{"tool": "retrieval", "input": {"query": query}}]

    def act(self, step: dict[str, Any]) -> dict[str, Any]:
        name = step.get("tool")
        fn = self.tools.get(name or "")
        if not fn:
            raise AgentToolError(f"Unknown tool: {name}")
        result = fn(**(step.get("input") or {}))
        return {"tool": name, "result": result}

    @staticmethod
    def reflect(results: list[dict[str, Any]]) -> str:
        if not results:
            return "I couldn't find an answer."
        last = results[-1]
        tool = last.get("tool")
        data = last.get("result") or {}
        if tool == "retrieval":
            if data.get("source_count", 0) == 0:
                return ""
            return data.get("text") or data.get("answer") or ""
        if tool == "macro_calculator":
            totals = data.get("totals") or {}
            if totals:
                return (
                    f"Estimated nutrition: Calories {totals.get('calories', 0)} kcal, "
                    f"Protein {totals.get('protein_g', 0)}g, Carbs {totals.get('carbs_g', 0)}g, "
                    f"Fat {totals.get('fat_g', 0)}g."
                )
            return "No nutrition estimate available."
        return str(data)

    def run(self, query: str) -> dict[str, Any]:
        trace: list[dict[str, Any]] = []
        steps = self.plan(query)
        trace.append({"type": "plan", "steps": steps})

        results: list[dict[str, Any]] = []
        for step in steps:
            tool_name = step.get("tool")
            if tool_name not in self.tools:
                trace.append(
                    {
                        "type": "note",
                        "note": f"Skipped '{tool_name}' because it is not available.",
                    }
                )
                continue
            try:
                out = self.act(step)
                results.append(out)
                res_dict = out.get("result") if isinstance(out.get("result"), dict) else {}
                trace.append(
                    {
                        "type": "action",
                        "tool": out.get("tool"),
                        "result_meta": {
                            k: v
                            for k, v in res_dict.items()
                            if k in ("k", "source_count", "confidence", "citations")
                        },
                    }
                )
            except Exception as exc:
                logger.warning("Agent step %s failed: %s", tool_name, exc)
                trace.append({"type": "error", "error": str(exc)})
                return {"answer": f"Agent error: {exc}", "trace": trace}

        answer = self.reflect(results)
        if self.verifier:
            try:
                verification = self.verifier(answer, results)
                trace.append(
                    {
                        "type": "verification",
                        "ok": verification.get("ok"),
                        "note": verification.get("note"),
                    }
                )
                if not verification.get("ok") and verification.get("fallback"):
                    answer = verification["fallback"]
            except Exception as exc:
                logger.warning("Agent verifier failed: %s", exc)
                trace.append({"type": "verification_error", "error": str(exc)})

        return {"answer": answer, "trace": trace}
