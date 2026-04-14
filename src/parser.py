"""Load YAML/JSON configs and extract tracked ConfigDiffGuard parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterator, Mapping

import yaml

try:
    from .rules import TRACKED_PARAMS
except ImportError:
    from rules import TRACKED_PARAMS

SUPPORTED_SUFFIXES: Final[tuple[str, ...]] = (".yaml", ".yml", ".json")


@dataclass(frozen=True, slots=True)
class ParsedConfig:
    source_path: Path
    raw: Any
    tracked: dict[str, Any]
    locations: dict[str, str]


def load_config(path: str | Path) -> Any:
    """Load a YAML or JSON file into Python data structures."""

    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(SUPPORTED_SUFFIXES)
        raise ValueError(f"Unsupported config format for {file_path}. Expected one of: {supported}")

    text = file_path.read_text(encoding="utf-8")

    if suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)

    if data is None:
        return {}

    if not isinstance(data, (dict, list)):
        raise TypeError(f"Config root must be a mapping or list, got {type(data).__name__}")

    return data


def extract_tracked_params(
    config: Any,
    tracked_params: tuple[str, ...] = TRACKED_PARAMS,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return tracked parameter values plus the config path each came from."""

    tracked_set = set(tracked_params)
    tracked: dict[str, Any] = {}
    locations: dict[str, str] = {}

    for path_parts, value in _walk_config(config):
        key = path_parts[-1]
        if key in tracked_set and key not in tracked:
            tracked[key] = value
            locations[key] = _format_path(path_parts)

    return tracked, locations


def parse_config(path: str | Path) -> ParsedConfig:
    """Load a config file and extract only the parameters ConfigDiffGuard tracks."""

    file_path = Path(path)
    raw = load_config(file_path)
    tracked, locations = extract_tracked_params(raw)
    return ParsedConfig(source_path=file_path, raw=raw, tracked=tracked, locations=locations)


def _walk_config(node: Any, path_parts: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Yield every keyed value in a nested mapping/list config tree."""

    if isinstance(node, Mapping):
        for key, value in node.items():
            next_path = path_parts + (str(key),)
            yield next_path, value
            yield from _walk_config(value, next_path)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            next_path = path_parts + (f"[{index}]",)
            yield from _walk_config(value, next_path)


def _format_path(path_parts: tuple[str, ...]) -> str:
    """Render a tuple path into a readable dotted path."""

    rendered = ""
    for part in path_parts:
        if part.startswith("["):
            rendered += part
        elif not rendered:
            rendered = part
        else:
            rendered += f".{part}"
    return rendered
