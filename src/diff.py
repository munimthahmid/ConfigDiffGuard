"""Compare extracted tracked parameters between two configs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

try:
    from .parser import ParsedConfig
    from .rules import TRACKED_PARAMS
except ImportError:
    from parser import ParsedConfig
    from rules import TRACKED_PARAMS

ChangeKind = Literal["added", "removed", "changed"]


@dataclass(frozen=True, slots=True)
class ParamChange:
    name: str
    kind: ChangeKind
    old_value: Any
    new_value: Any
    old_location: str | None
    new_location: str | None


def diff_tracked_configs(old: ParsedConfig, new: ParsedConfig) -> list[ParamChange]:
    """Return tracked parameters whose values differ between two configs."""

    changes: list[ParamChange] = []

    for name in _ordered_param_names(old, new):
        old_present = name in old.tracked
        new_present = name in new.tracked

        if not old_present and not new_present:
            continue

        if old_present and new_present and old.tracked[name] == new.tracked[name]:
            continue

        if old_present and new_present:
            kind: ChangeKind = "changed"
        elif old_present:
            kind = "removed"
        else:
            kind = "added"

        changes.append(
            ParamChange(
                name=name,
                kind=kind,
                old_value=old.tracked.get(name),
                new_value=new.tracked.get(name),
                old_location=old.locations.get(name),
                new_location=new.locations.get(name),
            )
        )

    return changes


def _ordered_param_names(old: ParsedConfig, new: ParsedConfig) -> list[str]:
    """Keep diffs stable by honoring the tracked parameter order first."""

    present = set(old.tracked) | set(new.tracked)
    ordered = [name for name in TRACKED_PARAMS if name in present]
    extras = sorted(present - set(TRACKED_PARAMS))
    return ordered + extras
