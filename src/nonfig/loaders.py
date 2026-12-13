"""Optional config loaders for YAML, TOML, and JSON formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

__all__ = ["load_config", "load_json", "load_toml", "load_yaml"]


def _ensure_dict(result: Any, path: str | Path, format_name: str) -> dict[str, Any]:
  """Validate that a config file parsed to a top-level mapping."""
  if not isinstance(result, dict):
    raise TypeError(
      f"{format_name} config at {path!s} must contain a top-level object, "
      + f"got {type(result).__name__}"
    )
  return cast("dict[str, Any]", result)


def load_json(path: str | Path) -> dict[str, Any]:
  """Load config from JSON file.

  Args:
    path: Path to the JSON file.

  Returns:
    Parsed configuration dictionary.
  """
  with Path(path).open(encoding="utf-8") as f:
    return _ensure_dict(json.load(f), path, "JSON")


def load_toml(path: str | Path) -> dict[str, Any]:
  """Load config from TOML file.

  Uses tomllib from Python 3.11+ stdlib.

  Args:
    path: Path to the TOML file.

  Returns:
    Parsed configuration dictionary.
  """
  import tomllib

  with Path(path).open("rb") as f:
    return _ensure_dict(tomllib.load(f), path, "TOML")


def load_yaml(path: str | Path) -> dict[str, Any]:
  """Load config from YAML file.

  Requires optional PyYAML dependency.

  Args:
    path: Path to the YAML file.

  Returns:
    Parsed configuration dictionary.

  Raises:
    ImportError: If PyYAML is not installed.
  """
  try:
    import yaml
  except ImportError as e:
    raise ImportError(
      "PyYAML is required for YAML support. Install with: pip install pyyaml"
    ) from e

  with Path(path).open(encoding="utf-8") as f:
    return _ensure_dict(yaml.safe_load(f), path, "YAML")


def load_config(path: str | Path) -> dict[str, Any]:
  """Load a config file, dispatching by file extension.

  Supports ``.json``, ``.toml``, ``.yaml``, and ``.yml`` files.

  Args:
    path: Path to the configuration file.

  Returns:
    Parsed configuration dictionary.

  Raises:
    ValueError: If the file extension is not supported.
  """
  suffix = Path(path).suffix.lower()
  if suffix == ".json":
    return load_json(path)
  if suffix == ".toml":
    return load_toml(path)
  if suffix in {".yaml", ".yml"}:
    return load_yaml(path)
  raise ValueError(
    f"Unsupported config file extension {suffix!r} for {path!s}. "
    + "Expected one of: .json, .toml, .yaml, .yml"
  )
