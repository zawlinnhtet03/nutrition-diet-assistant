"""Safety and citation verifier for agent responses."""

from __future__ import annotations

from typing import Any

SAFEGUARD_TOPICS = (
    "diagnose",
    "prescribe",
    "medication",
    "drug",
    "disease",
    "treat",
    "cure",
)


def basic_verifier(answer: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    ans = (answer or "").lower()
    note_parts: list[str] = []

    if any(tok in ans for tok in SAFEGUARD_TOPICS):
        note_parts.append("Medical-content detected; redirect to professional advice.")
        return {
            "ok": False,
            "note": "; ".join(note_parts),
            "fallback": (
                "I can provide general nutrition information, but I can't offer medical advice. "
                "Please consult a qualified healthcare professional for diagnosis or treatment."
            ),
        }

    if results:
        last = results[-1]
        if last.get("tool") == "retrieval":
            if not (last.get("result") or {}).get("source_count", 0):
                note_parts.append("No citations; low confidence.")

    return {"ok": True, "note": "; ".join(note_parts)}
