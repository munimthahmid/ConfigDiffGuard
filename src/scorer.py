"""Severity scoring and output-facing summaries for ConfigDiffGuard."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Final, Iterable, Literal, Protocol

Severity = Literal["LOW", "MEDIUM", "HIGH"]

SEVERITY_ORDER: Final[dict[Severity, int]] = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
}

SEVERITY_EXPLANATIONS: Final[dict[Severity, str]] = {
    "LOW": "small or weakly supported risk; manual review is enough",
    "MEDIUM": "known risky change pattern; validate before deployment",
    "HIGH": "strong match to repeated failures; block and verify first",
}

SEVERITY_POINTS: Final[dict[Severity, int]] = {
    "LOW": 1,
    "MEDIUM": 3,
    "HIGH": 5,
}


class WarningLike(Protocol):
    """Minimal warning interface needed for scoring."""

    severity: Severity
    family: str


@dataclass(frozen=True, slots=True)
class ScoreSummary:
    level: Severity
    points: int
    warning_count: int
    severity_counts: dict[Severity, int]
    family_counts: dict[str, int]


def max_severity(left: Severity, right: Severity) -> Severity:
    """Return the stronger of two severity labels."""

    return left if SEVERITY_ORDER[left] >= SEVERITY_ORDER[right] else right


def combine_severities(levels: Iterable[Severity], default: Severity = "LOW") -> Severity:
    """Collapse a sequence of severity labels into a single overall label."""

    overall = default
    for level in levels:
        overall = max_severity(overall, level)
    return overall


def score_warnings(warnings: Iterable[WarningLike], default: Severity = "LOW") -> ScoreSummary:
    """Compute a more useful overall severity summary from the warning set."""

    collected = list(warnings)
    if not collected:
        return ScoreSummary(
            level=default,
            points=0,
            warning_count=0,
            severity_counts={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            family_counts={},
        )

    severity_counter = Counter(warning.severity for warning in collected)
    family_counter = Counter(warning.family for warning in collected)
    points = sum(SEVERITY_POINTS[warning.severity] for warning in collected)

    if severity_counter["HIGH"] >= 1 or points >= 9:
        level: Severity = "HIGH"
    elif severity_counter["MEDIUM"] >= 1 or points >= 3:
        level = "MEDIUM"
    elif severity_counter["LOW"] >= 1:
        level = "LOW"
    else:
        level = default

    return ScoreSummary(
        level=level,
        points=points,
        warning_count=len(collected),
        severity_counts={
            "LOW": severity_counter.get("LOW", 0),
            "MEDIUM": severity_counter.get("MEDIUM", 0),
            "HIGH": severity_counter.get("HIGH", 0),
        },
        family_counts=dict(family_counter),
    )
