"""Compliance benchmark for the plan gate (paper §3.2.4 / §4.3 metrics).

Reports the metrics the paper names:
    ACS  acceptance score        gate decision vs. the labelled expectation (agreement)
    CVS  compliance verification recall on high-sodium cases (does the gate flag them?)
    trust pass rate              share of cited answers whose min trust T(a) clears tau_trust
plus mean J(a), mean S_soft, and how often a violating plan is repairable to a compliant one.

Usage:
    uv run --extra vision python evals/run_compliance_eval.py
    uv run --extra vision python evals/run_compliance_eval.py --cases evals/compliance_cases.json --repair
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nutrion.compliance import evaluate, gate_plan

DEFAULT_CASES = Path(__file__).with_name("compliance_cases.json")


def _flags(report: dict[str, Any]) -> set[str]:
    rules = {failure["rule"] for failure in report.get("hard_failures") or []}
    if (report.get("trust") or {}).get("T", 1.0) < (report.get("thresholds") or {}).get("trust", 0.0):
        rules.add("trust")
    if (report.get("justification") or {}).get("J", 1.0) < (report.get("thresholds") or {}).get("justification", 0.0):
        rules.add("justification")
    if (report.get("soft") or {}).get("S_soft", 1.0) < (report.get("thresholds") or {}).get("soft", 0.0):
        rules.add("soft")
    return rules


def run(cases: list[dict[str, Any]], *, repair: bool = False) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        report = evaluate(case["plan"], case["fields"], thresholds=case.get("thresholds"))
        repaired_ok: bool | None = None
        if repair and case["expect"] == "violation":
            _plan, repaired_report = gate_plan(case["plan"], case["fields"], max_steps=2)
            repaired_ok = bool(repaired_report["passed"])
        rows.append(
            {
                "name": case["name"],
                "expect": case["expect"],
                "got": "pass" if report["passed"] else "violation",
                "flags": sorted(_flags(report)),
                "tags": case.get("tags") or [],
                "J": report["justification"]["J"],
                "S_soft": report["soft"]["S_soft"],
                "T": report["trust"]["T"],
                "skipped": [s["nutrient"] for s in report["skipped_ceilings"]],
                "repaired_ok": repaired_ok,
            }
        )

    total = len(rows)
    agree = sum(1 for row in rows if row["expect"] == row["got"])
    sodium_cases = [row for row in rows if "high_sodium" in row["tags"]]
    sodium_flagged = sum(1 for row in sodium_cases if "nutrient_ceiling" in row["flags"])
    trust_cases = [row for row in rows if "trust" in row["tags"]]
    trust_pass = sum(
        1 for row in trust_cases if (row["got"] == "pass") == (row["expect"] == "pass")
    )
    violations = [row for row in rows if row["expect"] == "violation"]
    repaired = [row for row in violations if row["repaired_ok"]]

    return {
        "rows": rows,
        "n": total,
        "ACS": agree / total if total else 0.0,
        "CVS": sodium_flagged / len(sodium_cases) if sodium_cases else 0.0,
        "trust_pass_rate": trust_pass / len(trust_cases) if trust_cases else 0.0,
        "mean_J": sum(row["J"] for row in rows) / total if total else 0.0,
        "mean_S_soft": sum(row["S_soft"] for row in rows) / total if total else 0.0,
        "repair_rate": (len(repaired) / len(violations)) if violations and repair else None,
        "skipped_cases": sum(1 for row in rows if row["skipped"]),
    }


def print_report(result: dict[str, Any], *, repair: bool, verbose: bool) -> None:
    if verbose:
        print("| Case | Expect | Got | Flags | J | S_soft | T | Skipped |")
        print("| --- | --- | --- | --- | ---: | ---: | ---: | --- |")
        for row in result["rows"]:
            flags = ", ".join(row["flags"]) or "—"
            skipped = ", ".join(row["skipped"]) or "—"
            print(
                f"| `{row['name']}` | {row['expect']} | {row['got']} | {flags} "
                f"| {row['J']:.2f} | {row['S_soft']:.2f} | {row['T']:.2f} | {skipped} |"
            )
        print()

    print("| Metric | Value | Cases |")
    print("| --- | ---: | ---: |")
    print(f"| ACS (gate agreement) | {result['ACS']:.2%} | {result['n']} |")
    print(f"| CVS (high-sodium recall) | {result['CVS']:.2%} | {sum(1 for r in result['rows'] if 'high_sodium' in r['tags'])} |")
    print(f"| Trust pass rate | {result['trust_pass_rate']:.2%} | {sum(1 for r in result['rows'] if 'trust' in r['tags'])} |")
    print(f"| Mean J(a) | {result['mean_J']:.3f} | {result['n']} |")
    print(f"| Mean S_soft | {result['mean_S_soft']:.3f} | {result['n']} |")
    print(f"| Ceilings skipped (no data) | {result['skipped_cases']} | {result['n']} |")
    if repair and result["repair_rate"] is not None:
        print(f"| Repair success | {result['repair_rate']:.2%} | {sum(1 for r in result['rows'] if r['expect'] == 'violation')} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Nutrion compliance benchmark.")
    parser.add_argument("--cases", type=str, default=str(DEFAULT_CASES))
    parser.add_argument("--repair", action="store_true", help="also measure repair success on violations")
    parser.add_argument("--verbose", action="store_true", help="print per-case decisions")
    args = parser.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    result = run(cases, repair=args.repair)
    print_report(result, repair=args.repair, verbose=args.verbose)


if __name__ == "__main__":
    main()
