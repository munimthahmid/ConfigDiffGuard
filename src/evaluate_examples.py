"""Evaluate representative example diffs against the implemented rule families."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from .parser import parse_config
    from .rules import (
        RiskWarning,
        evaluate_all_rules,
    )
    from .scorer import score_warnings
except ImportError:
    from parser import parse_config
    from rules import (
        RiskWarning,
        evaluate_all_rules,
    )
    from scorer import score_warnings


@dataclass(frozen=True, slots=True)
class CaseResult:
    case_id: str
    title: str
    grounded_issue_ids: tuple[int, ...]
    expected_rules: tuple[str, ...]
    actual_rules: tuple[str, ...]
    expected_families: tuple[str, ...]
    actual_families: tuple[str, ...]
    warning_count: int
    risk_level: str
    passed: bool


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the evaluation CLI."""

    parser = argparse.ArgumentParser(
        description="Evaluate representative ConfigDiffGuard examples against expected rule hits."
    )
    parser.add_argument(
        "--manifest",
        default="examples/evaluation_cases.json",
        help="Path to the evaluation-case manifest JSON file",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Evaluate example cases and print a small markdown report."""

    args = build_arg_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = (repo_root / args.manifest).resolve()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = [evaluate_case(case, repo_root) for case in manifest["cases"]]
    print(render_report(results))
    return 0


def evaluate_case(case: dict[str, Any], repo_root: Path) -> CaseResult:
    """Run one example case through the implemented warning families."""

    old_config = parse_config(repo_root / case["old"])
    new_config = parse_config(repo_root / case["new"])
    env_config = parse_config(repo_root / case["env"]) if "env" in case else None
    env_params = env_config.tracked if env_config else {}

    warnings: list[RiskWarning] = evaluate_all_rules(
        old_params=old_config.tracked,
        new_params=new_config.tracked,
        env_params=env_params,
    )

    actual_rules = tuple(sorted({warning.rule_id for warning in warnings}))
    actual_families = tuple(sorted({warning.family for warning in warnings}))
    expected_rules = tuple(case["expected_rules"])
    expected_families = tuple(case["expected_families"])
    score = score_warnings(warnings)

    passed = set(expected_rules).issubset(actual_rules) and set(expected_families).issubset(actual_families)

    return CaseResult(
        case_id=case["id"],
        title=case["title"],
        grounded_issue_ids=tuple(case.get("grounded_issue_ids", [])),
        expected_rules=expected_rules,
        actual_rules=actual_rules,
        expected_families=expected_families,
        actual_families=actual_families,
        warning_count=len(warnings),
        risk_level=score.level,
        passed=passed,
    )


def render_report(results: list[CaseResult]) -> str:
    """Render a compact markdown evaluation report."""

    passed = sum(result.passed for result in results)
    total = len(results)

    lines = [
        "# Example Evaluation",
        "",
        f"Overall: `{passed}/{total}` representative cases hit the intended rules and families.",
        "",
        "| Case | Grounded issues | Expected rules | Actual rules | Risk | Result |",
        "|---|---|---|---|---|---|",
    ]

    for result in results:
        grounded = ", ".join(f"`#{issue_id}`" for issue_id in result.grounded_issue_ids)
        expected = ", ".join(f"`{rule}`" for rule in result.expected_rules)
        actual = ", ".join(f"`{rule}`" for rule in result.actual_rules)
        outcome = "PASS" if result.passed else "MISS"
        lines.append(
            f"| {result.title} | {grounded} | {expected} | {actual} | `{result.risk_level}` | `{outcome}` |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
