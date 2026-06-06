"""Generic script entrypoint support for nonfig configs and search spaces."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, cast, get_origin

from pydantic_core import PydanticUndefined

from nonfig.generation import wrap_external
from nonfig.models import MakeableModel, recursive_make
from nonfig.search import SearchParam, default_search_space

__all__ = [
  "ScriptSpec",
  "SearchableValue",
  "describe_config",
  "dump_payload",
  "execute",
  "load",
  "parse_key_value_overrides",
  "run",
]

SCRIPT_CONFIG_VERSION = 1
DEFAULT_SEARCH_SEP = "__"
_OMIT = object()

_LOADING_SCRIPT: ContextVar[bool] = ContextVar("_LOADING_SCRIPT", default=False)
_REGISTERED_SCRIPT: ContextVar[ScriptSpec | None] = ContextVar(
  "_REGISTERED_SCRIPT", default=None
)


@dataclass(frozen=True)
class SearchableValue:
  """Config template plus search overrides for one searchable script field."""

  name: str
  config: MakeableModel[Any]
  overrides: dict[str, Any] = field(default_factory=dict)
  sep: str = DEFAULT_SEARCH_SEP

  def search_space(self) -> dict[str, SearchParam]:
    """Return this searchable's effective nonfig search space."""
    space = dict(default_search_space(self.config, sep=self.sep))
    for path, value in self.overrides.items():
      spec = search_param_from_json(value)
      if spec is None:
        space.pop(path, None)
      else:
        space[path] = spec
    return space


@dataclass(frozen=True)
class ScriptSpec:
  """Registered nonfig script entrypoint."""

  target: Callable[..., Any]
  config_cls: type[MakeableModel[Any]]
  searchables: tuple[str, ...] = ()
  defaults: dict[str, Any] = field(default_factory=dict)
  sep: str = DEFAULT_SEARCH_SEP

  def config(self, overrides: Mapping[str, Any] | None = None) -> MakeableModel[Any]:
    """Build this script's top-level Config."""
    config = self.config_cls(**dict(self.defaults))
    return cast("MakeableModel[Any]", _merge_config_value(config, overrides or {}))


def run(
  target: Callable[..., Any],
  *,
  searchables: Sequence[str] = (),
  defaults: Mapping[str, Any] | None = None,
  sep: str = DEFAULT_SEARCH_SEP,
) -> ScriptSpec | Any:
  """Register a callable as a nonfig script entrypoint.

  ``target`` is wrapped with nonfig's greedy wrapper so every parameter becomes
  part of the script config. Fields listed in ``searchables`` are kept as Config
  templates at execution time; all other fields are recursively materialized
  once before the target is called.
  """
  spec = ScriptSpec(
    target=target,
    config_cls=wrap_external(target),
    searchables=tuple(searchables),
    defaults=dict(defaults) if defaults else {},
    sep=sep,
  )
  _REGISTERED_SCRIPT.set(spec)
  if _LOADING_SCRIPT.get():
    return spec
  if _target_module_is_main(target):
    return run_argv(spec, sys.argv[1:])
  return spec


def run_argv(spec: ScriptSpec, argv: Sequence[str]) -> Any:
  """Run a registered script from argv-like arguments."""
  if not argv:
    return execute(spec)
  command, *rest = argv
  if command == "dump":
    sys.stdout.write(f"{json.dumps(dump_payload(spec), indent=2, sort_keys=True)}\n")
    return None
  if command in {"help", "help-config"}:
    sys.stdout.write(describe_config(spec))
    return None
  if command == "run":
    return execute(spec, **_parse_run_args(rest))
  return execute(spec, config_overrides=parse_key_value_overrides(argv))


def load(path: str | Path) -> ScriptSpec:
  """Load a Python script file and return its registered nonfig script spec."""
  script_path = Path(path)
  module_name = f"_nonfig_script_{script_path.stem}_{abs(hash(script_path.resolve()))}"
  spec = importlib.util.spec_from_file_location(module_name, script_path)
  if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load script from {script_path}")
  module = importlib.util.module_from_spec(spec)
  loading_token = _LOADING_SCRIPT.set(True)
  previous_script = _REGISTERED_SCRIPT.set(None)
  previous_module = sys.modules.get(module_name, _OMIT)
  try:
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    registered = _REGISTERED_SCRIPT.get()
  finally:
    if previous_module is _OMIT:
      sys.modules.pop(module_name, None)
    else:
      sys.modules[module_name] = cast("ModuleType", previous_module)
    _REGISTERED_SCRIPT.reset(previous_script)
    _LOADING_SCRIPT.reset(loading_token)
  if registered is None:
    raise RuntimeError(f"{script_path} did not call nonfig.script.run(...)")
  return registered


def dump_payload(spec: ScriptSpec) -> dict[str, Any]:
  """Return editable static config plus per-searchable search space."""
  config = spec.config()
  return {
    "version": SCRIPT_CONFIG_VERSION,
    "config": _jsonable(config),
    "search": {
      name: search_space_payload(_searchable_config(config, name), sep=spec.sep)
      for name in spec.searchables
    },
  }


def describe_config(spec: ScriptSpec) -> str:
  """Return a readable field listing for a registered script config."""
  lines = [f"Configuration for {spec.target.__name__}:"]
  for line in _describe_model(spec.config()):
    lines.append(f"  {line}")
  return "\n".join(lines) + "\n"


def _describe_model(
  config: MakeableModel[Any],
  *,
  prefix: str = "",
  active: set[type[Any]] | None = None,
) -> list[str]:
  if active is None:
    active = set()

  config_cls = type(config)
  if config_cls in active:
    return []
  active.add(config_cls)

  lines: list[str] = []
  try:
    for name, field_info in config_cls.model_fields.items():
      if name.startswith("_"):
        continue

      value = getattr(config, name)
      path = f"{prefix}.{name}" if prefix else name
      if isinstance(value, MakeableModel):
        lines.append(f"{path} (nested config)")
        lines.extend(
          _describe_model(cast("MakeableModel[Any]", value), prefix=path, active=active)
        )
        continue

      annotation = _annotation_name(field_info.annotation)
      lines.append(f"{path} [{annotation}] = {value!r}")
  finally:
    active.remove(config_cls)
  return lines


def execute(
  spec: ScriptSpec,
  *,
  config_path: str | Path | None = None,
  search_config_path: str | Path | None = None,
  config_overrides: Mapping[str, Any] | None = None,
) -> Any:
  """Execute a registered script with static configs made once."""
  config = spec.config(
    _merge_config_overrides(
      _load_config_overrides(config_path),
      config_overrides or {},
    )
  )
  search_overrides = _merge_search_overrides(
    _load_search_overrides(config_path, allow_absent=True),
    _load_search_overrides(search_config_path),
  )
  kwargs = _execution_kwargs(spec, config, search_overrides)
  return spec.target(**kwargs)


def search_space_payload(
  config: MakeableModel[Any], *, sep: str = DEFAULT_SEARCH_SEP
) -> dict[str, Any]:
  """Return an editable JSON payload for one nonfig searchable config."""
  return {
    "separator": sep,
    "parameters": {
      path: search_param_payload(param)
      for path, param in sorted(default_search_space(config, sep=sep).items())
    },
  }


def search_param_payload(param: SearchParam) -> dict[str, Any]:
  """Serialize one nonfig ``SearchParam`` for script dumps."""
  entry: dict[str, Any] = {
    "mode": "search",
    "type": _annotation_name(param.annotation),
  }
  if param.default is not PydanticUndefined:
    entry["default"] = _jsonable(param.default)
  if param.choices:
    entry["choices"] = _jsonable(param.choices)
  bounds = _bounds_from_param(param)
  if bounds:
    entry["bounds"] = bounds
  return entry


def search_param_from_json(entry: Any) -> SearchParam | None:
  """Convert one editable search JSON entry into a nonfig search override."""
  if not isinstance(entry, Mapping):
    return SearchParam(annotation=Any, choices=(entry,))

  mapping_entry = cast("Mapping[str, Any]", entry)
  if "value" in mapping_entry:
    return None
  if "choices" in mapping_entry and mapping_entry["choices"] is not None:
    return SearchParam(
      annotation=_annotation_from_name(mapping_entry.get("type")),
      choices=tuple(mapping_entry["choices"]),
    )
  if "range" in mapping_entry:
    choices = _range_choices(mapping_entry["range"])
    return SearchParam(
      annotation=_annotation_from_name(mapping_entry.get("type"), choices),
      choices=choices,
    )
  if "bounds" in mapping_entry and mapping_entry.get("mode", "search") == "search":
    return _param_from_bounds(mapping_entry)
  return None


def _execution_kwargs(
  spec: ScriptSpec,
  config: MakeableModel[Any],
  search_overrides: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
  kwargs: dict[str, Any] = {}
  searchable_names = set(spec.searchables)
  for name in type(config).model_fields:
    value = getattr(config, name)
    if name in searchable_names:
      kwargs[name] = SearchableValue(
        name=name,
        config=cast("MakeableModel[Any]", value),
        overrides=dict(search_overrides.get(name, {})),
        sep=spec.sep,
      )
    else:
      kwargs[name] = recursive_make(value)
  return kwargs


def _searchable_config(config: MakeableModel[Any], name: str) -> MakeableModel[Any]:
  if name not in type(config).model_fields:
    raise ValueError(f"Unknown searchable field {name!r}")
  value = getattr(config, name)
  if not isinstance(value, MakeableModel):
    raise TypeError(f"Searchable field {name!r} must be a nonfig Config value")
  return cast("MakeableModel[Any]", value)


def _merge_config_value(current: Any, update: Any) -> Any:
  if isinstance(current, MakeableModel) and isinstance(update, Mapping):
    mapping_update = cast("Mapping[str, Any]", update)
    model_current = cast("MakeableModel[Any]", current)
    values = {
      name: getattr(model_current, name) for name in type(model_current).model_fields
    }
    for key, value in mapping_update.items():
      if key not in type(model_current).model_fields:
        raise ValueError(
          f"Unknown config field {key!r} for {type(model_current).__name__}"
        )
      values[str(key)] = _merge_config_value(getattr(model_current, str(key)), value)
    return type(model_current)(**values)

  if isinstance(current, Mapping) and isinstance(update, Mapping):
    mapping_current = cast("Mapping[Any, Any]", current)
    mapping_update = cast("Mapping[Any, Any]", update)
    merged = dict(mapping_current)
    for key, value in mapping_update.items():
      merged[key] = _merge_config_value(merged.get(key), value)
    return merged

  if isinstance(current, list | tuple) and isinstance(update, list | tuple):
    seq_current = cast("Sequence[Any]", current)
    seq_update = cast("Sequence[Any]", update)
    merged_items = [
      _merge_config_value(seq_current[index], value)
      if index < len(seq_current)
      else value
      for index, value in enumerate(seq_update)
    ]
    return tuple(merged_items) if isinstance(current, tuple) else merged_items

  return update


def _merge_config_overrides(
  *overrides: Mapping[str, Any],
) -> dict[str, Any]:
  result: dict[str, Any] = {}
  for override in overrides:
    for key, value in override.items():
      result[key] = (
        _merge_config_overrides(
          cast("Mapping[str, Any]", result[key]),
          cast("Mapping[str, Any]", value),
        )
        if (
          key in result
          and isinstance(result[key], Mapping)
          and isinstance(value, Mapping)
        )
        else value
      )
  return result


def _load_config_overrides(path: str | Path | None) -> dict[str, Any]:
  if path is None:
    return {}
  payload = _load_json(path)
  if not isinstance(payload, Mapping):
    raise TypeError("Config JSON must contain an object")
  mapping_payload = cast("Mapping[str, Any]", payload)
  config_payload = mapping_payload.get("config", mapping_payload)
  if not isinstance(config_payload, Mapping):
    raise TypeError("Config JSON 'config' must contain an object")
  return dict(cast("Mapping[str, Any]", config_payload))


def _load_search_overrides(
  path: str | Path | None,
  *,
  allow_absent: bool = False,
) -> dict[str, dict[str, Any]]:
  if path is None:
    return {}
  payload = _load_json(path)
  if not isinstance(payload, Mapping):
    raise TypeError("Search config JSON must contain an object")
  mapping_payload = cast("Mapping[str, Any]", payload)
  if "search" in mapping_payload:
    raw_search = mapping_payload["search"]
  elif allow_absent:
    return {}
  else:
    raw_search = mapping_payload
  if not isinstance(raw_search, Mapping):
    raise TypeError("Search config JSON 'search' must contain an object")

  mapping_raw_search = cast("Mapping[str, Any]", raw_search)
  result: dict[str, dict[str, Any]] = {}
  for name, value in mapping_raw_search.items():
    if not isinstance(value, Mapping):
      raise TypeError(f"Search config for {name!r} must contain an object")

    mapping_value = cast("Mapping[str, Any]", value)
    params = mapping_value.get("parameters", mapping_value)
    if not isinstance(params, Mapping):
      raise TypeError(f"Search parameters for {name!r} must contain an object")
    result[str(name)] = dict(cast("Mapping[str, Any]", params))
  return result


def _merge_search_overrides(
  *overrides: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
  result: dict[str, dict[str, Any]] = {}
  for searchable_overrides in overrides:
    for name, parameters in searchable_overrides.items():
      result[name] = dict(result.get(name, {})) | dict(parameters)
  return result


def _load_json(path: str | Path) -> Any:
  return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_run_args(args: Sequence[str]) -> dict[str, Any]:
  result: dict[str, Any] = {}
  overrides: list[str] = []
  index = 0
  while index < len(args):
    arg = args[index]
    if arg == "--config":
      if index + 1 >= len(args):
        raise ValueError("--config requires a path")
      result["config_path"] = args[index + 1]
      index += 2
    elif arg == "--search-config":
      if index + 1 >= len(args):
        raise ValueError("--search-config requires a path")
      result["search_config_path"] = args[index + 1]
      index += 2
    else:
      overrides.append(arg)
      index += 1
  if overrides:
    result["config_overrides"] = parse_key_value_overrides(overrides)
  return result


def parse_key_value_overrides(args: Sequence[str]) -> dict[str, Any]:
  """Parse dotted ``key=value`` overrides into a nested mapping."""
  updates: dict[str, Any] = {}
  for arg in args:
    if "=" not in arg:
      raise ValueError(f"Expected key=value override, got {arg!r}")
    key, value = arg.split("=", 1)
    parts = key.split(".")
    if not key or any(not part for part in parts):
      raise ValueError(f"Override key must be a dotted path, got {key!r}")
    _set_nested(updates, parts, _parse_scalar(value), key)
  return updates


def _set_nested(
  target: dict[str, Any],
  parts: list[str],
  value: Any,
  path: str,
) -> None:
  current: dict[str, Any] = target
  for part in parts[:-1]:
    if part not in current:
      child: dict[str, Any] = {}
      current[part] = child
      current = child
      continue

    existing = current[part]
    if isinstance(existing, dict):
      current = cast("dict[str, Any]", existing)
    else:
      raise ValueError(
        f"Cannot apply override {path!r}: prefix {part!r} is already a value"
      )

  leaf = parts[-1]
  if leaf in current and isinstance(current[leaf], dict):
    raise ValueError(
      f"Cannot apply override {path!r}: existing value for {leaf!r} is an object"
    )
  current[leaf] = value


def _parse_scalar(value: str) -> Any:
  if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
    try:
      parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
      return value[1:-1]
    return parsed if isinstance(parsed, str) else value[1:-1]

  if value.lower() in {"true", "yes"}:
    return True
  if value.lower() in {"false", "no"}:
    return False
  if value.lower() == "none":
    return None
  try:
    return int(value)
  except ValueError:
    pass
  try:
    return float(value)
  except ValueError:
    return value


def _constraint_value(metadata: tuple[Any, ...], attr: str) -> Any:
  for item in metadata:
    if hasattr(item, attr):
      return getattr(item, attr)
  return None


def _bounds_from_param(param: SearchParam) -> dict[str, Any]:
  metadata = (*param.metadata, *param.suggested)
  bounds: dict[str, Any] = {}
  low = _constraint_value(metadata, "ge")
  high = _constraint_value(metadata, "le")
  step = _constraint_value(metadata, "multiple_of")
  if low is not None:
    bounds["low"] = _jsonable(low)
  if high is not None:
    bounds["high"] = _jsonable(high)
  if step is not None:
    bounds["step"] = _jsonable(step)
  return bounds


def _param_from_bounds(entry: Mapping[str, Any]) -> SearchParam:
  from nonfig.constraints import Ge, Le, MultipleOf

  bounds = entry["bounds"]
  metadata: list[Any] = []
  suggested: list[Any] = []
  if "low" in bounds:
    metadata.append(Ge[bounds["low"]])
  if "high" in bounds:
    metadata.append(Le[bounds["high"]])
  if "step" in bounds:
    suggested.append(MultipleOf[bounds["step"]])
  return SearchParam(
    annotation=_annotation_from_name(
      entry.get("type"),
      (bounds.get("low"), bounds.get("high"), bounds.get("step")),
    ),
    metadata=tuple(metadata),
    suggested=tuple(suggested),
  )


def _range_choices(spec: Mapping[str, Any]) -> tuple[Any, ...]:
  try:
    import numpy as np
  except ImportError as exc:  # pragma: no cover - optional range syntax dependency.
    raise RuntimeError(
      "NumPy is required for range-based search config entries"
    ) from exc

  start = spec["start"]
  stop = spec["stop"]
  step = spec.get("step", 1)
  return tuple(
    cast("Any", item.item() if isinstance(item, np.generic) else item)
    for item in cast("Iterable[Any]", np.arange(start, stop, step))
  )


def _annotation_name(annotation: Any) -> str:
  if annotation is int:
    return "int"
  if annotation is float:
    return "float"
  if annotation is bool:
    return "bool"
  if annotation is str:
    return "str"
  if get_origin(annotation) is not None:
    return str(get_origin(annotation))
  return getattr(annotation, "__name__", str(annotation))


def _annotation_from_name(name: str | None, values: Any = None) -> Any:
  if name == "int":
    return int
  if name == "float":
    return float
  if name == "bool":
    return bool
  if name == "str":
    return str
  if values and all(
    isinstance(item, int) and not isinstance(item, bool) for item in values
  ):
    return int
  if values and all(
    isinstance(item, int | float) and not isinstance(item, bool) for item in values
  ):
    return float
  return Any


def _jsonable(value: Any) -> Any:
  """Return a JSON-compatible value, omitting callable runtime hooks."""
  if isinstance(value, MakeableModel):
    result: dict[str, Any] = {}
    model_value = cast("MakeableModel[Any]", value)
    for name in type(model_value).model_fields:
      if name.startswith("_"):
        continue
      serialized = _jsonable(getattr(model_value, name))
      if serialized is not _OMIT:
        result[name] = serialized
    return result
  if callable(value):
    return _OMIT
  if isinstance(value, Mapping):
    mapping_value = cast("Mapping[Any, Any]", value)
    result = {}
    for key, item in mapping_value.items():
      serialized = _jsonable(item)
      if serialized is not _OMIT:
        result[str(key)] = serialized
    return result
  if isinstance(value, list | tuple):
    seq_value = cast("Sequence[Any]", value)
    return [
      serialized for item in seq_value if (serialized := _jsonable(item)) is not _OMIT
    ]
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, date | datetime):
    return value.isoformat()
  if isinstance(value, str | int | float | bool) or value is None:
    return value
  return repr(value)


def _target_module_is_main(target: Callable[..., Any]) -> bool:
  module = sys.modules.get(getattr(target, "__module__", ""))
  return isinstance(module, ModuleType) and module.__name__ == "__main__"
