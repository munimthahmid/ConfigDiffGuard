"""CLI entry point for ConfigDiffGuard."""

from __future__ import annotations

import argparse
import json
import sys

try:
    from .diff import ParamChange, diff_tracked_configs
    from .parser import parse_config
    from .rules import (
        RiskWarning,
        evaluate_all_rules,
    )
    from .scorer import (
        ScoreSummary,
        SEVERITY_EXPLANATIONS,
        SEVERITY_ORDER,
        score_warnings,
    )
except ImportError:
    from diff import ParamChange, diff_tracked_configs
    from parser import parse_config
    from rules import (
        RiskWarning,
        evaluate_all_rules,
    )
    from scorer import ScoreSummary, SEVERITY_EXPLANATIONS, SEVERITY_ORDER, score_warnings


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the ConfigDiffGuard CLI argument parser."""

    parser = argparse.ArgumentParser(
        description="Compare two vLLM config files and print changed tracked fields."
    )
    parser.add_argument("--old", required=True, help="Path to the old YAML/JSON config")
    parser.add_argument("--new", required=True, help="Path to the new YAML/JSON config")
    parser.add_argument(
        "--env",
        help="Optional YAML/JSON environment metadata file with keys like gpu_count and gpu_type",
    )
    parser.add_argument(
        "--hide-diff",
        action="store_true",
        help="Hide the changed-field section and show only the risk report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load configs, print tracked diffs, and evaluate implemented warning families."""

    args = build_arg_parser().parse_args(argv)

    try:
        old_config = parse_config(args.old)
        new_config = parse_config(args.new)
        env_config = parse_config(args.env) if args.env else None
    except (FileNotFoundError, PermissionError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    changes = diff_tracked_configs(old_config, new_config)
    env_params = env_config.tracked if env_config else {}
    warnings = evaluate_all_rules(
        old_params=old_config.tracked,
        new_params=new_config.tracked,
        env_params=env_params,
    )
    warnings = sort_warnings(warnings)
    score = score_warnings(warnings)

    print(f"Old config: {old_config.source_path}")
    print(f"New config: {new_config.source_path}")
    print(f"Tracked parameters found: old={len(old_config.tracked)}, new={len(new_config.tracked)}")
    if env_config:
        print(f"Environment metadata: {env_config.source_path} ({_render_env_summary(env_config.tracked)})")
    print()

    print(f"Risk level: {score.level}")
    print(f"Summary: {render_score_summary(score)}")
    print(f"Guidance: {SEVERITY_EXPLANATIONS[score.level]}")
    print()

    if not args.hide_diff and not changes:
        print("Changed tracked fields: none")
        print()
    elif not args.hide_diff:
        print(f"Changed tracked fields ({len(changes)}):")
        for index, change in enumerate(changes, start=1):
            print(f"{index}. {render_change(change)}")
        print()

    if not warnings:
        print("Warnings: none from implemented rule families.")
        return 0

    print(f"Warnings ({len(warnings)}):")
    for index, warning in enumerate(warnings, start=1):
        print(render_warning(index, warning))
    return 0


def render_change(change: ParamChange) -> str:
    """Render one changed tracked field as a readable CLI line."""

    old_value = "<missing>" if change.kind == "added" else _format_value(change.old_value)
    new_value = "<missing>" if change.kind == "removed" else _format_value(change.new_value)

    detail = f"{change.name}: {old_value} -> {new_value}"
    if change.kind != "changed":
        detail += f" [{change.kind}]"
    return detail


def render_warning(index: int, warning: RiskWarning) -> str:
    """Render one warning block for the CLI."""

    headline = _warning_headline(warning)
    lines = [
        f"{index}. {headline}",
        f"   Type: {format_family_name(warning.family)}",
        f"   Severity: {warning.severity}",
        f"   Reason: {warning.reason}",
    ]
    for item in _extra_evidence(warning):
        lines.append(f"   Evidence: {item}")
    return "\n".join(lines)


def _format_value(value: object) -> str:
    """Format values consistently for CLI output."""

    try:
        return json.dumps(value, sort_keys=True)
    except TypeError:
        return repr(value)


def _render_env_summary(env_params: dict[str, object]) -> str:
    """Show the most useful environment keys inline in the header."""

    parts: list[str] = []
    if "gpu_count" in env_params:
        parts.append(f"gpu_count={env_params['gpu_count']}")
    if "gpu_type" in env_params:
        parts.append(f"gpu_type={env_params['gpu_type']}")
    return ", ".join(parts) if parts else "no tracked env keys found"


def sort_warnings(warnings: list[RiskWarning]) -> list[RiskWarning]:
    """Sort warnings by severity first, then by family and summary."""

    return sorted(
        warnings,
        key=lambda warning: (
            -SEVERITY_ORDER[warning.severity],
            format_family_name(warning.family),
            warning.summary,
        ),
    )


def render_score_summary(score: ScoreSummary) -> str:
    """Render a compact overall score line."""

    severity_parts = []
    for level in ("HIGH", "MEDIUM", "LOW"):
        count = score.severity_counts[level]
        if count:
            severity_parts.append(f"{count} {level}")

    family_count = len(score.family_counts)
    severity_text = ", ".join(severity_parts) if severity_parts else "no warnings"
    family_text = f"{family_count} family" if family_count == 1 else f"{family_count} families"
    return f"{score.warning_count} warnings, {score.points} points, {severity_text} across {family_text}"


def format_family_name(family: str) -> str:
    """Convert internal family ids into user-facing labels."""

    labels = {
        "resource_parallelism_mismatch": "Resource / Parallelism Mismatch",
        "memory_pressure_risk": "Memory Pressure Risk",
        "incompatible_combination": "Suspicious / Incompatible Combination",
    }
    return labels.get(family, family.replace("_", " ").title())


def _warning_headline(warning: RiskWarning) -> str:
    """Prefer a concrete first evidence item as the warning headline."""

    if warning.rule_id in {"C3.2", "C3.3", "C3.4"}:
        return warning.summary
    if warning.evidence:
        return warning.evidence[0]
    return warning.summary


def _extra_evidence(warning: RiskWarning) -> tuple[str, ...]:
    """Avoid repeating the first evidence line when it is used as the headline."""

    if warning.evidence:
        return warning.evidence[1:]
    return ()


if __name__ == "__main__":
    raise SystemExit(main())
