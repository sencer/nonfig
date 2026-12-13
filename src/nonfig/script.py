"""Generic script entrypoint support for nonfig configs and search spaces."""

# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
import difflib
from enum import Enum
import json
import math
from pathlib import Path
import runpy
import sys
from types import ModuleType
from typing import Any, cast, get_origin

from annotated_types import (
  BaseMetadata,
  Ge as _Ge,
  Gt as _Gt,
  Le as _Le,
  Lt as _Lt,
  MaxLen as _MaxLen,
  MinLen as _MinLen,
  MultipleOf as _MultipleOf,
)
from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from nonfig.constraints import (
  Ge,
  Gt,
  Le,
  Lt,
  MaxLen,
  MinLen,
  MultipleOf,
  Pattern,
  PatternConstraint,
)
from nonfig.generation import wrap_external
from nonfig.loaders import load_toml, load_yaml
from nonfig.models import (
  HyperMarker,
  MakeableModel,
  is_leaf_metadata,
  recursive_make,
)
from nonfig.search import (
  LogScale,
  LogScaleSpec,
  Powers,
  PowersSpec,
  SearchParam,
  default_search_space,
)

__all__ = [
  "ScriptConfigError",
  "ScriptLoadError",
  "ScriptNotFoundError",
  "ScriptSpec",
  "SearchableValue",
  "describe_config",
  "dump_payload",
  "execute",
  "format_validation_error",
  "load",
  "main",
  "parse_key_value_overrides",
  "prepare",
  "run",
  "run_argv",
  "search_space_payload",
  "usage",
]

SCRIPT_CONFIG_VERSION = 1
DEFAULT_SEARCH_SEP = "__"
_OMIT = object()
_MAX_COMPACT_POWER_CHOICES = 10_000
_MAX_COMPACT_POWER_BITS = 1_000_000
_MAX_COMPACT_POWER_VALUE_BITS = 10_000

_LOADING_SCRIPT: ContextVar[bool] = ContextVar("_LOADING_SCRIPT", default=False)

_USAGE = """\
usage: {prog} [help | dump [--compact] | run] [--config FILE] [--search-config FILE]
       {prog:{width}} [key=value ...]

Run {name} with its configuration. Nested fields use dots: opt.lr=0.001.

commands:
  help             show this message and the configuration fields
  dump             print the configuration and search spaces as JSON
  run              run (the default when no command is given)

options:
  --config FILE         load configuration values (and search overrides) from JSON, TOML, or YAML
  --search-config FILE  load search-space overrides from JSON, TOML, or YAML
"""


class ScriptConfigError(ValueError):
  """A script was given an invalid command line or configuration."""


class ScriptLoadError(RuntimeError):
  """A script file ran but did not register itself with :func:`run`."""


class ScriptNotFoundError(FileNotFoundError):
  """The script file passed to :func:`load` does not exist."""


class _ScriptRegistered(BaseException):
  """Stops a script that ``load()`` is executing once it calls ``run()``.

  A ``BaseException`` so that ``except Exception`` in user code cannot
  swallow it.
  """

  def __init__(self, spec: ScriptSpec) -> None:
    super().__init__()
    self.spec = spec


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
      if spec is _UNTOUCHED:
        continue
      if spec is None:
        space.pop(path, None)
      else:
        space[path] = cast("SearchParam", spec)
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
    # Apply overrides before constructing the model. Constructing defaults first
    # rejects configs with required fields even when those fields are supplied by
    # the CLI or a config file.
    values: dict[str, Any] = {}
    for name, field_info in self.config_cls.model_fields.items():
      if name.startswith("_"):
        continue
      default = field_info.get_default(call_default_factory=True)
      if default is not PydanticUndefined:
        values[name] = default

    for key, value in self.defaults.items():
      _check_field(self.config_cls, key)
      values[key] = value

    for key, value in (overrides or {}).items():
      _check_field(self.config_cls, key)
      if key in values:
        values[key] = _merge_config_value(values[key], value, path=key)
      else:
        values[key] = value
    return self.config_cls(**values)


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

  When the target's module is ``__main__`` (``python train.py ...``), the
  command line is handled immediately (see :func:`run_argv`). Otherwise the
  registered :class:`ScriptSpec` is returned.
  """
  spec = ScriptSpec(
    target=target,
    config_cls=wrap_external(target),
    searchables=tuple(searchables),
    defaults=dict(defaults) if defaults else {},
    sep=sep,
  )
  if _LOADING_SCRIPT.get():
    raise _ScriptRegistered(spec)
  if _target_module_is_main(target):
    return main(spec, sys.argv[1:])
  return spec


def main(spec: ScriptSpec, argv: Sequence[str]) -> Any:
  """Handle a script command line like a CLI: usage errors exit with status 2.

  Errors raised while parsing arguments, reading config files or validating
  the configuration are printed without a traceback. Errors raised by the
  script's own code propagate unchanged.
  """
  try:
    return run_argv(spec, argv)
  except ScriptConfigError as error:
    sys.stderr.write(f"error: {error}\n")
    raise SystemExit(2) from None


def usage(spec: ScriptSpec, prog: str | None = None) -> str:
  """Return the command-line help for a script, including its config fields."""
  prog = prog or Path(sys.argv[0]).name or "script"
  name = getattr(spec.target, "__name__", "the script")
  text = _USAGE.format(prog=prog, width=len(prog), name=name)
  return f"{text}\n{describe_config(spec)}"


def run_argv(spec: ScriptSpec, argv: Sequence[str]) -> Any:
  """Run a registered script from argv-like arguments.

  ``argv`` is ``[command] [--config FILE] [--search-config FILE] [key=value ...]``
  where ``command`` is ``run`` (default), ``dump [--compact]`` or ``help``.
  Invalid arguments or configuration raise :class:`ScriptConfigError`.
  """
  command, rest = (argv[0], list(argv[1:])) if argv else ("run", list[str]())
  if command in {"help", "help-config", "--help", "-h"}:
    sys.stdout.write(usage(spec))
    return None
  if command == "dump":
    unknown = [arg for arg in rest if arg != "--compact"]
    if unknown:
      raise ScriptConfigError(f"dump accepts only --compact, got {unknown[0]!r}")
    payload = _user_errors(lambda: dump_payload(spec, compact="--compact" in rest))
    sys.stdout.write(f"{json.dumps(payload, indent=2, sort_keys=True)}\n")
    return None
  args = rest if command == "run" else argv
  if any(arg in {"--help", "-h"} for arg in args):
    sys.stdout.write(usage(spec))
    return None
  config, search_overrides = _user_errors(
    lambda: _resolve_config(spec, **_parse_run_args(args))
  )
  # Building the configured objects runs the user's constructors: their
  # errors are the script's own and propagate with a traceback.
  return spec.target(**_execution_kwargs(spec, config, search_overrides))


def load(path: str | Path) -> ScriptSpec:
  """Load a script file and return the spec it registers with :func:`run`.

  The file runs as ``__main__`` (so ``if __name__ == "__main__":`` guards
  are entered) and stops as soon as it calls ``script.run(...)``.
  """
  script_path = Path(path)
  if not script_path.is_file():
    raise ScriptNotFoundError(f"Script not found: {script_path}")
  loading_token = _LOADING_SCRIPT.set(True)
  try:
    runpy.run_path(str(script_path), run_name="__main__")
  except _ScriptRegistered as registered:
    return registered.spec
  finally:
    _LOADING_SCRIPT.reset(loading_token)
  raise ScriptLoadError(f"{script_path} did not call nonfig.script.run(...)")


def dump_payload(spec: ScriptSpec, *, compact: bool = False) -> dict[str, Any]:
  """Return editable static config plus per-searchable search space.

  Default exact encoding (compact=False) round-trips supported built-in tagged
  constraints/search hints and preserves default/choices (unsupported custom/opaque
  metadata raises TypeError directing compact). Lossy compact encoding (compact=True)
  omits pattern/length/opaque metadata while preserving representable choices and
  numeric bounds/inclusivity/step/log.
  """
  config = spec.config()
  return {
    "version": SCRIPT_CONFIG_VERSION,
    "config": _config_jsonable(config),
    "search": {
      name: search_space_payload(
        _searchable_config(config, name), sep=spec.sep, compact=compact
      )
      for name in spec.searchables
    },
  }


def describe_config(spec: ScriptSpec) -> str:
  """Return a readable field listing for a registered script config."""
  lines = [f"Configuration for {spec.target.__name__}:"]
  for line in _describe_model(spec.config_cls, defaults=spec.defaults):
    lines.append(f"  {line}")
  return "\n".join(lines) + "\n"


def _describe_model(
  config_or_cls: MakeableModel[Any] | type[MakeableModel[Any]],
  *,
  defaults: Mapping[str, Any] | None = None,
  prefix: str = "",
  active: set[type[Any]] | None = None,
) -> list[str]:
  if active is None:
    active = set()

  is_instance = isinstance(config_or_cls, MakeableModel)
  config_cls = type(config_or_cls) if is_instance else config_or_cls
  if config_cls in active:
    return []
  active.add(config_cls)

  lines: list[str] = []
  try:
    for name, field_info in config_cls.model_fields.items():
      if name.startswith("_"):
        continue

      if is_instance:
        value: Any = getattr(config_or_cls, name)
      else:
        value = field_info.get_default(call_default_factory=True)
        if defaults and name in defaults:
          override = defaults[name]
          value = (
            _merge_config_value(
              value, override, path=f"{prefix}.{name}" if prefix else name
            )
            if value is not PydanticUndefined
            else override
          )

      path = f"{prefix}.{name}" if prefix else name
      if isinstance(value, MakeableModel):
        lines.append(f"{path} (nested config)")
        lines.extend(
          _describe_model(cast("MakeableModel[Any]", value), prefix=path, active=active)
        )
        continue

      annotation = _annotation_name(field_info.annotation)
      if value is PydanticUndefined:
        lines.append(f"{path} [{annotation}] (required)")
      else:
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
  return spec.target(
    **prepare(
      spec,
      config_path=config_path,
      search_config_path=search_config_path,
      config_overrides=config_overrides,
    )
  )


def prepare(
  spec: ScriptSpec,
  *,
  config_path: str | Path | None = None,
  search_config_path: str | Path | None = None,
  config_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Build the keyword arguments :func:`execute` passes to the script target."""
  config, search_overrides = _resolve_config(
    spec,
    config_path=config_path,
    search_config_path=search_config_path,
    config_overrides=config_overrides,
  )
  return _execution_kwargs(spec, config, search_overrides)


def _resolve_config(
  spec: ScriptSpec,
  *,
  config_path: str | Path | None = None,
  search_config_path: str | Path | None = None,
  config_overrides: Mapping[str, Any] | None = None,
) -> tuple[MakeableModel[Any], dict[str, dict[str, Any]]]:
  """Read config files and overrides and validate the script's Config.

  Runs no user code beyond Config validators, so every error raised here is
  a configuration problem.
  """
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
  return config, search_overrides


def _user_errors[T](build: Callable[[], T]) -> T:
  """Run ``build``, reporting configuration problems as ScriptConfigError."""
  try:
    return build()
  except ScriptConfigError:
    raise
  except ValidationError as error:
    raise ScriptConfigError(format_validation_error(error)) from error
  except (ValueError, TypeError, OSError) as error:
    raise ScriptConfigError(str(error)) from error


def format_validation_error(error: ValidationError) -> str:
  """Format a Pydantic error as ``invalid configuration`` plus one line per field."""
  lines = ["invalid configuration:"]
  for detail in error.errors(include_url=False):
    path = ".".join(str(part) for part in detail["loc"]) or "<root>"
    lines.append(f"  {path}: {detail['msg']}")
  return "\n".join(lines)


_UNTOUCHED = object()


def _exact_json_value(
  value: Any,
  item: Any,
  *,
  context: str = "metadata/suggested item",
  active: set[int] | None = None,
) -> Any:
  if isinstance(value, Enum):
    return {
      "$nonfig": "enum",
      "module": type(value).__module__,
      "qualname": type(value).__qualname__,
      "name": value.name,
    }
  if isinstance(value, str | int | float | bool) or value is None:
    if isinstance(value, float) and not math.isfinite(value):
      raise TypeError(
        f"Unsupported {context} {item!r} in exact search payload; use compact=True"
      )
    return value
  if isinstance(value, list | tuple | Mapping | set | frozenset):
    active = set() if active is None else active
    value_id = id(cast("Any", value))
    if value_id in active:
      raise TypeError(
        f"Unsupported {context} {item!r} in exact search payload; use compact=True"
      )
    active.add(value_id)
    try:
      if isinstance(value, list):
        return [_exact_json_value(v, v, context=context, active=active) for v in value]
      if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
          raise TypeError(
            f"Unsupported {context} {item!r} in exact search payload; use compact=True"
          )
        return {
          "$nonfig": "dict",
          "items": {
            key: _exact_json_value(val, val, context=context, active=active)
            for key, val in value.items()
          },
        }
      if isinstance(value, set | frozenset):
        return {
          "$nonfig": "set" if isinstance(value, set) else "frozenset",
          "items": [
            _exact_json_value(v, v, context=context, active=active) for v in value
          ],
        }
      return {
        "$nonfig": "tuple",
        "items": [
          _exact_json_value(v, v, context=context, active=active) for v in value
        ],
      }
    finally:
      active.remove(value_id)
  if isinstance(value, datetime):
    return {"$nonfig": "datetime", "value": value.isoformat()}
  if isinstance(value, date):
    return {"$nonfig": "date", "value": value.isoformat()}
  if isinstance(value, Path):
    return {"$nonfig": "path", "value": str(value)}
  if isinstance(value, Decimal):
    return {"$nonfig": "decimal", "value": str(value)}
  raise TypeError(
    f"Unsupported {context} {item!r} in exact search payload; use compact=True"
  )


def _exact_value_from_json(value: Any) -> Any:
  if isinstance(value, list):
    return [_exact_value_from_json(item) for item in value]
  if not isinstance(value, Mapping) or "$nonfig" not in value:
    return (
      {key: _exact_value_from_json(item) for key, item in value.items()}
      if isinstance(value, Mapping)
      else value
    )
  mapping = cast("Mapping[str, Any]", value)
  kind = mapping["$nonfig"]
  if kind == "dict":
    items = mapping.get("items")
    if not isinstance(items, Mapping) or not all(isinstance(key, str) for key in items):
      raise ValueError("Exact dict value requires an 'items' object")
    return {key: _exact_value_from_json(item) for key, item in items.items()}
  if kind == "tuple":
    items = mapping.get("items")
    if not isinstance(items, list):
      raise ValueError("Exact tuple value requires an 'items' list")
    return tuple(_exact_value_from_json(item) for item in items)
  if kind in {"set", "frozenset"}:
    items = mapping.get("items")
    if not isinstance(items, list):
      raise ValueError(f"Exact {kind} value requires an 'items' list")
    decoded = (_exact_value_from_json(item) for item in items)
    return set(decoded) if kind == "set" else frozenset(decoded)
  raw = mapping.get("value")
  if kind == "datetime" and isinstance(raw, str):
    return datetime.fromisoformat(raw)
  if kind == "date" and isinstance(raw, str):
    return date.fromisoformat(raw)
  if kind == "path" and isinstance(raw, str):
    return Path(raw)
  if kind == "decimal" and isinstance(raw, str):
    return Decimal(raw)
  if kind == "enum":
    module = mapping.get("module")
    qualname = mapping.get("qualname")
    name = mapping.get("name")
    if not all(isinstance(item, str) for item in (module, qualname, name)):
      raise ValueError("Exact enum value requires module, qualname, and name")
    for enum_type in reversed(tuple(_enum_subclasses(Enum))):
      if (
        enum_type.__module__ == module
        and enum_type.__qualname__ == qualname
        and name in enum_type.__members__
      ):
        return enum_type[cast("str", name)]
    raise ValueError(f"Exact enum value {module}.{qualname}.{name} is not loaded")
  raise ValueError(f"Unknown exact value kind {kind!r}")


def _enum_subclasses(enum_type: type[Enum]) -> Iterable[type[Enum]]:
  for child in enum_type.__subclasses__():
    yield child
    yield from _enum_subclasses(child)


def _tags(entry: Mapping[str, Any]) -> tuple[str, ...]:
  raw = entry.get("tags", [])
  if not isinstance(raw, list) or not all(isinstance(tag, str) for tag in raw):
    raise ValueError("'tags' must be a list of strings")
  return tuple(cast("list[str]", raw))


def _serialize_tag_item(
  item: Any, *, is_suggested: bool = False
) -> dict[str, Any] | None:
  if item is HyperMarker or isinstance(item, HyperMarker) or is_leaf_metadata(item):
    return None
  if isinstance(item, type):
    if issubclass(item, HyperMarker):
      return None
    if item is LogScale:
      return {"kind": "log_scale"}
  elif type(item) is _Ge:
    return {"kind": "ge", "value": _exact_json_value(item.ge, item)}
  elif type(item) is _Gt:
    return {"kind": "gt", "value": _exact_json_value(item.gt, item)}
  elif type(item) is _Le:
    return {"kind": "le", "value": _exact_json_value(item.le, item)}
  elif type(item) is _Lt:
    return {"kind": "lt", "value": _exact_json_value(item.lt, item)}
  elif type(item) is _MinLen:
    return {"kind": "min_length", "value": _exact_json_value(item.min_length, item)}
  elif type(item) is _MaxLen:
    return {"kind": "max_length", "value": _exact_json_value(item.max_length, item)}
  elif type(item) is _MultipleOf:
    return {
      "kind": "multiple_of",
      "value": _exact_json_value(item.multiple_of, item),
    }
  elif type(item) is PatternConstraint:
    return {"kind": "pattern", "value": _exact_json_value(item.pattern, item)}
  elif (
    isinstance(item, BaseMetadata)
    and type(item).__module__.startswith("pydantic.")
    and set(vars(item)) == {"pattern"}
  ):
    return {
      "kind": "pattern",
      "value": _exact_json_value(vars(item)["pattern"], item),
    }

  if item is LogScale or (isinstance(item, LogScale) and type(item) is LogScale):
    return {"kind": "log_scale"}
  if isinstance(item, LogScaleSpec) and type(item) is LogScaleSpec:
    return {"kind": "log_scale", "base": _exact_json_value(item.base, item)}
  if isinstance(item, PowersSpec) and type(item) is PowersSpec:
    return {
      "kind": "powers",
      "base": _exact_json_value(item.base, item),
      "start": _exact_json_value(item.start, item),
      "stop": _exact_json_value(item.stop, item),
      "step": _exact_json_value(item.step, item),
    }
  if is_suggested:
    return {"kind": "value", "value": _exact_json_value(item, item)}

  raise TypeError(
    f"Unsupported metadata/suggested item {item!r} in exact search payload; use compact=True"
  )


def _is_json_native(value: Any, active: set[int] | None = None) -> bool:
  if isinstance(value, float):
    return math.isfinite(value)
  if isinstance(value, str | int | bool) or value is None:
    return True
  if isinstance(value, list | dict):
    active = set() if active is None else active
    value_id = id(cast("Any", value))
    if value_id in active:
      return False
    active.add(value_id)
    try:
      if isinstance(value, list):
        return all(_is_json_native(item, active) for item in cast("list[Any]", value))
      mapping = cast("dict[Any, Any]", value)
      return all(
        isinstance(key, str) and _is_json_native(item, active)
        for key, item in mapping.items()
      )
    finally:
      active.remove(value_id)
  return False


def _parse_tag_item(tag: Any, *, is_suggested: bool = False) -> Any:
  if not isinstance(tag, Mapping) or "kind" not in tag:
    raise ValueError(
      f"Search tag entry must be an object with a 'kind' field, got: {tag!r}"
    )

  tag_map = cast("Mapping[str, Any]", tag)
  kind: Any = tag_map["kind"]
  if not isinstance(kind, str):
    raise ValueError(f"Search tag 'kind' must be a string, got: {kind!r}")
  try:
    _exact_json_value(dict(tag_map), tag_map)
  except TypeError as exc:
    raise ValueError("Search tags must contain only finite JSON-native values") from exc
  if kind == "ge":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'ge' tag")
    return Ge[_exact_value_from_json(tag_map["value"])]
  if kind == "gt":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'gt' tag")
    return Gt[_exact_value_from_json(tag_map["value"])]
  if kind == "le":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'le' tag")
    return Le[_exact_value_from_json(tag_map["value"])]
  if kind == "lt":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'lt' tag")
    return Lt[_exact_value_from_json(tag_map["value"])]
  if kind == "min_length":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'min_length' tag")
    return MinLen[_exact_value_from_json(tag_map["value"])]
  if kind == "max_length":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'max_length' tag")
    return MaxLen[_exact_value_from_json(tag_map["value"])]
  if kind == "multiple_of":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'multiple_of' tag")
    return MultipleOf[_exact_value_from_json(tag_map["value"])]
  if kind == "pattern":
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'pattern' tag")
    return Pattern[_exact_value_from_json(tag_map["value"])]
  if kind == "log_scale":
    if "base" in tag_map:
      return LogScale[_exact_value_from_json(tag_map["base"])]
    return LogScale
  if kind == "powers":
    if "base" not in tag_map or "start" not in tag_map or "stop" not in tag_map:
      raise ValueError("Powers tag requires 'base', 'start', and 'stop'")
    step: Any = tag_map.get("step", 1)
    return Powers[
      _exact_value_from_json(tag_map["base"]),
      _exact_value_from_json(tag_map["start"]),
      _exact_value_from_json(tag_map["stop"]),
      _exact_value_from_json(step),
    ]
  if kind == "value":
    if not is_suggested:
      raise ValueError("'value' tags are only valid in the 'suggested' array")
    if "value" not in tag_map:
      raise ValueError("Missing 'value' for 'value' tag")
    return _exact_value_from_json(tag_map["value"])

  raise ValueError(f"Unknown search tag kind {kind!r}")


def _compact_power_values(item: PowersSpec) -> tuple[int | float, ...]:
  try:
    end = item.stop + (1 if item.step > 0 else -1)
    count = len(range(item.start, end, item.step))
    if count > _MAX_COMPACT_POWER_CHOICES:
      return ()
    if isinstance(item.base, int) and abs(item.base) > 1:
      value_bits = item.base.bit_length() * max(item.start, item.stop, 0)
      if (
        value_bits > _MAX_COMPACT_POWER_VALUE_BITS
        or value_bits * count > _MAX_COMPACT_POWER_BITS
      ):
        return ()
    return item.values
  except ArithmeticError:
    return ()


def search_space_payload(
  config: MakeableModel[Any],
  *,
  sep: str = DEFAULT_SEARCH_SEP,
  compact: bool = False,
) -> dict[str, Any]:
  """Return an editable JSON payload for one nonfig searchable config.

  Default exact encoding (compact=False) round-trips supported built-in tagged
  constraints/search hints and preserves default/choices (unsupported custom/opaque
  metadata raises TypeError directing compact). Lossy compact encoding (compact=True)
  omits pattern/length/opaque metadata while preserving representable choices and
  numeric bounds/inclusivity/step/log.
  """
  encoding = "compact" if compact else "exact"
  return {
    "encoding": encoding,
    "separator": sep,
    "parameters": {
      path: search_param_payload(param, compact=compact)
      for path, param in sorted(default_search_space(config, sep=sep).items())
    },
  }


def search_param_payload(
  param: SearchParam, *, compact: bool = False
) -> dict[str, Any]:
  """Serialize one nonfig ``SearchParam`` for script dumps.

  Default exact encoding (compact=False) round-trips supported built-in tagged
  constraints/search hints and preserves default/choices (unsupported custom/opaque
  metadata raises TypeError directing compact). Lossy compact encoding (compact=True)
  omits pattern/length/opaque metadata while preserving representable choices and
  numeric bounds/inclusivity/step/log.
  """
  if compact:
    entry: dict[str, Any] = {"type": _annotation_name(param.annotation)}
    if param.default is not PydanticUndefined:
      default = _compact_default_jsonable(param.default)
      if default is not _OMIT and _is_json_native(default):
        entry["default"] = default

    choices_list: list[Any] = [item for item in param.choices if _is_json_native(item)]
    for item in param.suggested:
      if type(item) is PowersSpec:
        for val in _compact_power_values(item):
          if _is_json_native(val) and not any(
            type(existing) is type(val) and existing == val for existing in choices_list
          ):
            choices_list.append(val)
      elif _is_json_native(item) and not any(
        type(existing) is type(item) and existing == item for existing in choices_list
      ):
        choices_list.append(item)

    if choices_list:
      entry["choices"] = _jsonable(tuple(choices_list))

    bounds = _compact_bounds_from_param(param)
    if bounds:
      entry["bounds"] = bounds
    if param.tags:
      entry["tags"] = list(param.tags)
    return entry

  entry = {
    "mode": "search",
    "type": _annotation_name(param.annotation),
  }
  if param.default is not PydanticUndefined:
    entry["default"] = _exact_json_value(
      param.default, param.default, context="default"
    )
  if param.choices:
    entry["choices"] = [
      _exact_json_value(item, item, context="choice") for item in param.choices
    ]
  if param.tags:
    entry["tags"] = list(param.tags)

  if param.metadata:
    meta_list = [
      res
      for item in param.metadata
      if (res := _serialize_tag_item(item, is_suggested=False)) is not None
    ]
    if meta_list:
      entry["metadata"] = meta_list

  if param.suggested:
    sug_list = [
      res
      for item in param.suggested
      if (res := _serialize_tag_item(item, is_suggested=True)) is not None
    ]
    if sug_list:
      entry["suggested"] = sug_list

  return entry


def search_param_from_json(entry: Any) -> SearchParam | object | None:
  """Convert one editable search JSON entry into a nonfig search override."""
  if not isinstance(entry, Mapping):
    return SearchParam(annotation=Any, choices=(entry,))

  mapping_entry = cast("Mapping[str, Any]", entry)
  default = _exact_value_from_json(mapping_entry.get("default", PydanticUndefined))

  has_metadata = "metadata" in mapping_entry and mapping_entry["metadata"] is not None
  has_suggested = (
    "suggested" in mapping_entry and mapping_entry["suggested"] is not None
  )

  if has_metadata or has_suggested:
    metadata_items: list[Any] = []
    suggested_items: list[Any] = []
    if has_metadata:
      raw_meta = mapping_entry["metadata"]
      if not isinstance(raw_meta, list):
        raise ValueError(
          f"'metadata' tag array must be a list, got {type(raw_meta).__name__}"
        )
      for tag in cast("list[Any]", raw_meta):
        metadata_items.append(_parse_tag_item(tag, is_suggested=False))
    if has_suggested:
      raw_sug = mapping_entry["suggested"]
      if not isinstance(raw_sug, list):
        raise ValueError(
          f"'suggested' tag array must be a list, got {type(raw_sug).__name__}"
        )
      for tag in cast("list[Any]", raw_sug):
        suggested_items.append(_parse_tag_item(tag, is_suggested=True))

    if "bounds" in mapping_entry:
      bounded = _param_from_bounds(mapping_entry, default=default)
      metadata_items = [
        item for item in metadata_items if type(item) not in {_Ge, _Gt, _Le, _Lt}
      ]
      suggested_items = [
        item
        for item in suggested_items
        if type(item) not in {_MultipleOf, LogScaleSpec} and item is not LogScale
      ]
      metadata_items.extend(bounded.metadata)
      suggested_items.extend(bounded.suggested)
    tags = _tags(mapping_entry)
    raw_choices = mapping_entry.get("choices")
    if raw_choices is not None and not isinstance(raw_choices, list):
      raise ValueError("'choices' must be a list")
    choices = tuple(cast("list[Any]", raw_choices)) if raw_choices is not None else ()
    return SearchParam(
      annotation=_annotation_from_name(mapping_entry.get("type")),
      default=default,
      metadata=tuple(metadata_items),
      suggested=tuple(suggested_items),
      choices=tuple(_exact_value_from_json(item) for item in choices),
      tags=tags,
    )

  if mapping_entry.get("mode") == "off" or "value" in mapping_entry:
    return None

  if mapping_entry.get("choices") is not None:
    raw_choices = mapping_entry["choices"]
    if not isinstance(raw_choices, list):
      raise ValueError("'choices' must be a list")
    tags = _tags(mapping_entry)
    choices = tuple(_exact_value_from_json(item) for item in raw_choices)
    if "bounds" in mapping_entry:
      bounded = _param_from_bounds(mapping_entry, default=default)
      return SearchParam(
        annotation=bounded.annotation,
        default=bounded.default,
        metadata=bounded.metadata,
        suggested=bounded.suggested,
        choices=choices,
        tags=tags,
      )
    return SearchParam(
      annotation=_annotation_from_name(mapping_entry.get("type")),
      default=default,
      choices=choices,
      tags=tags,
    )

  if "range" in mapping_entry:
    choices = _range_choices(mapping_entry["range"])
    tags = _tags(mapping_entry)
    return SearchParam(
      annotation=_annotation_from_name(mapping_entry.get("type"), choices),
      default=default,
      choices=choices,
      tags=tags,
    )

  if "bounds" in mapping_entry:
    tags = _tags(mapping_entry)
    param = _param_from_bounds(mapping_entry, default=default)
    if tags:
      param = SearchParam(
        annotation=param.annotation,
        default=param.default,
        metadata=param.metadata,
        suggested=param.suggested,
        choices=param.choices,
        tags=tags,
      )
    return param

  if "tags" in mapping_entry or "default" in mapping_entry:
    return SearchParam(
      annotation=_annotation_from_name(mapping_entry.get("type")),
      default=default,
      tags=_tags(mapping_entry),
    )

  if mapping_entry.get("mode") == "search" or "type" in mapping_entry:
    return _UNTOUCHED

  # Unrecognized mapping with no known search keys — treat as passthrough (unchanged)
  return _UNTOUCHED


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


def _check_field(
  config_cls: type[MakeableModel[Any]], key: str, path: str = ""
) -> None:
  """Reject unknown config keys with a suggestion for likely typos."""
  if key in config_cls.model_fields:
    return
  full = f"{path}.{key}" if path else key
  close = difflib.get_close_matches(key, list(config_cls.model_fields), n=1)
  hint = (
    f"; did you mean {f'{path}.{close[0]}' if path else close[0]!r}?" if close else ""
  )
  raise ValueError(f"Unknown config field {full!r}{hint}")


def _prefixed(error: ValidationError, path: str) -> ValidationError:
  """Re-anchor a nested model's validation errors at ``path`` in the root config."""
  prefix = tuple(path.split("."))
  return ValidationError.from_exception_data(
    error.title,
    [
      cast("Any", {**detail, "loc": (*prefix, *detail["loc"])})
      for detail in error.errors(include_url=False)
    ],
  )


def _merge_config_value(current: Any, update: Any, *, path: str = "") -> Any:
  if isinstance(current, MakeableModel) and isinstance(update, Mapping):
    mapping_update = cast("Mapping[str, Any]", update)
    model_current = cast("MakeableModel[Any]", current)
    model_cls = type(model_current)
    values = {name: getattr(model_current, name) for name in model_cls.model_fields}
    for key, value in mapping_update.items():
      _check_field(model_cls, str(key), path)
      values[str(key)] = _merge_config_value(
        getattr(model_current, str(key)), value, path=f"{path}.{key}"
      )
    try:
      return model_cls(**values)
    except ValidationError as error:
      raise _prefixed(error, path) from None

  if isinstance(current, Mapping) and isinstance(update, Mapping):
    mapping_current = cast("Mapping[Any, Any]", current)
    mapping_update = cast("Mapping[Any, Any]", update)
    merged = dict(mapping_current)
    for key, value in mapping_update.items():
      merged[key] = _merge_config_value(merged.get(key), value, path=f"{path}.{key}")
    return merged

  if isinstance(current, list | tuple) and isinstance(update, list | tuple):
    seq_current = cast("Sequence[Any]", current)
    seq_update = cast("Sequence[Any]", update)
    merged_items = [
      _merge_config_value(seq_current[index], value, path=f"{path}.{index}")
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
  return cast(
    "dict[str, Any]",
    _exact_value_from_json(dict(cast("Mapping[str, Any]", config_payload))),
  )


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
  file_path = Path(path)
  suffix = file_path.suffix.lower()
  if suffix == ".toml":
    return load_toml(file_path)
  if suffix in {".yaml", ".yml"}:
    return load_yaml(file_path)
  return json.loads(file_path.read_text(encoding="utf-8"))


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
    elif arg.startswith("--config="):
      path_value = arg.split("=", 1)[1]
      if not path_value:
        raise ValueError("--config requires a path")
      result["config_path"] = path_value
      index += 1
    elif arg == "--search-config":
      if index + 1 >= len(args):
        raise ValueError("--search-config requires a path")
      result["search_config_path"] = args[index + 1]
      index += 2
    elif arg.startswith("--search-config="):
      path_value = arg.split("=", 1)[1]
      if not path_value:
        raise ValueError("--search-config requires a path")
      result["search_config_path"] = path_value
      index += 1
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


def _constraint_values(
  metadata: tuple[Any, ...], constraint_type: type[Any], attr: str
) -> list[int | float]:
  return [
    value
    for item in metadata
    if type(item) is constraint_type
    and isinstance((value := getattr(item, attr)), int | float)
    and not isinstance(value, bool)
    and (not isinstance(value, float) or math.isfinite(value))
  ]


def _find_log_scale(items: tuple[Any, ...]) -> Any | None:
  for item in items:
    if item is LogScale or type(item) is LogScale:
      return item
    if (
      isinstance(item, LogScaleSpec)
      and type(item) is LogScaleSpec
      and not isinstance(item.base, bool)
      and (not isinstance(item.base, float) or math.isfinite(item.base))
    ):
      return item
  return None


def _compact_bounds_from_param(param: SearchParam) -> dict[str, Any]:
  metadata_and_suggested = (*param.metadata, *param.suggested)
  bounds: dict[str, Any] = {}

  low_candidates = [
    *((value, True) for value in _constraint_values(metadata_and_suggested, _Ge, "ge")),
    *(
      (value, False) for value in _constraint_values(metadata_and_suggested, _Gt, "gt")
    ),
  ]
  if low_candidates:
    low, inclusive = max(
      low_candidates, key=lambda candidate: (candidate[0], not candidate[1])
    )
    bounds["low"] = _jsonable(low)
    bounds["low_inclusive"] = inclusive

  high_candidates = [
    *((value, True) for value in _constraint_values(metadata_and_suggested, _Le, "le")),
    *(
      (value, False) for value in _constraint_values(metadata_and_suggested, _Lt, "lt")
    ),
  ]
  if high_candidates:
    high, inclusive = min(
      high_candidates, key=lambda candidate: (candidate[0], candidate[1])
    )
    bounds["high"] = _jsonable(high)
    bounds["high_inclusive"] = inclusive

  steps = _constraint_values(metadata_and_suggested, _MultipleOf, "multiple_of")
  if steps:
    bounds["step"] = steps[0]

  log_item = _find_log_scale(metadata_and_suggested)
  if log_item is not None:
    if type(log_item) is LogScaleSpec:
      bounds["log"] = log_item.base
    else:
      bounds["log"] = True

  return bounds


def _param_from_bounds(
  entry: Mapping[str, Any], *, default: Any = PydanticUndefined
) -> SearchParam:
  raw_bounds = entry["bounds"]
  if not isinstance(raw_bounds, Mapping):
    raise ValueError("'bounds' must be an object")
  bounds = cast("Mapping[str, Any]", raw_bounds)
  metadata: list[Any] = []
  suggested: list[Any] = []

  def finite_number(name: str) -> int | float:
    value = bounds[name]
    if (
      not isinstance(value, int | float)
      or isinstance(value, bool)
      or (isinstance(value, float) and not math.isfinite(value))
    ):
      raise ValueError(f"'bounds.{name}' must be a finite number")
    return value

  def inclusive(name: str) -> bool:
    value = bounds.get(name, True)
    if not isinstance(value, bool):
      raise ValueError(f"'bounds.{name}' must be a boolean")
    return value

  def is_log_base(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
      return False
    return (
      value > 0
      and value != 1
      and (not isinstance(value, float) or math.isfinite(value))
    )

  if "low" in bounds:
    low = finite_number("low")
    low_inclusive = inclusive("low_inclusive")
    metadata.append(Ge[low] if low_inclusive else Gt[low])
  elif "low_inclusive" in bounds:
    inclusive("low_inclusive")

  if "high" in bounds:
    high = finite_number("high")
    high_inclusive = inclusive("high_inclusive")
    metadata.append(Le[high] if high_inclusive else Lt[high])
  elif "high_inclusive" in bounds:
    inclusive("high_inclusive")

  if "step" in bounds:
    suggested.append(MultipleOf[finite_number("step")])

  if "log" in bounds:
    log_val = bounds["log"]
    if log_val is False:
      pass
    elif log_val is True:
      suggested.append(LogScale)
    elif is_log_base(log_val):
      suggested.append(LogScale[log_val])
    else:
      raise ValueError(
        "'bounds.log' must be false, true, or a finite base other than 1"
      )

  return SearchParam(
    annotation=_annotation_from_name(
      entry.get("type"),
      (bounds.get("low"), bounds.get("high"), bounds.get("step")),
    ),
    default=default,
    metadata=tuple(metadata),
    suggested=tuple(suggested),
  )


def _range_choices(spec: Any) -> tuple[Any, ...]:
  if not isinstance(spec, Mapping):
    raise ValueError("'range' must be an object")
  if "start" not in spec or "stop" not in spec:
    raise ValueError("'range' requires 'start' and 'stop'")
  try:
    import numpy as np
  except ImportError as exc:  # pragma: no cover - optional range syntax dependency.
    raise RuntimeError(
      "NumPy is required for range-based search config entries"
    ) from exc

  try:
    start = cast("Any", spec["start"])
    stop = cast("Any", spec["stop"])
    step = cast("Any", spec.get("step", 1))
    return tuple(
      cast("Any", item.item() if isinstance(item, np.generic) else item)
      for item in cast("Iterable[Any]", np.arange(start, stop, step))
    )
  except (TypeError, ValueError, OverflowError) as exc:
    raise ValueError("Invalid 'range' values") from exc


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


def _config_jsonable(
  value: Any, *, path: str = "config", active: set[int] | None = None
) -> Any:
  """Encode script config values losslessly where the config format supports it."""
  if callable(value):
    return _OMIT
  if isinstance(value, MakeableModel):
    result: dict[str, Any] = {}
    model_value = cast("MakeableModel[Any]", value)
    for name in type(model_value).model_fields:
      if name.startswith("_"):
        continue
      serialized = _config_jsonable(
        getattr(model_value, name), path=f"{path}.{name}", active=active
      )
      if serialized is not _OMIT:
        result[name] = serialized
    return result
  if isinstance(value, Mapping | list | tuple | set | frozenset):
    active = set() if active is None else active
    value_id = id(cast("Any", value))
    if value_id in active:
      raise TypeError(f"Cannot serialize config field {path}: cyclic value")
    active.add(value_id)
    try:
      if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
          raise TypeError(
            f"Cannot serialize config field {path}: mapping keys must be strings"
          )
        values = {
          key: serialized
          for key, item in value.items()
          if (serialized := _config_jsonable(item, path=f"{path}.{key}", active=active))
          is not _OMIT
        }
        # Escape a user mapping that happens to resemble one of our type tags.
        return {"$nonfig": "dict", "items": values} if "$nonfig" in values else values
      if isinstance(value, list):
        list_value = cast("list[Any]", value)
        return [
          serialized
          for index, item in enumerate(list_value)
          if (
            serialized := _config_jsonable(item, path=f"{path}[{index}]", active=active)
          )
          is not _OMIT
        ]
      items = [
        _config_jsonable(item, path=f"{path}[]", active=active) for item in value
      ]
      if any(item is _OMIT for item in items):
        raise TypeError(
          f"Cannot serialize config field {path}: omitted value in container"
        )
      if isinstance(value, tuple):
        return {"$nonfig": "tuple", "items": items}
      return {
        "$nonfig": "set" if isinstance(value, set) else "frozenset",
        "items": items,
      }
    finally:
      active.remove(value_id)
  try:
    return _exact_json_value(value, value, context=f"config field {path}")
  except TypeError as exc:
    raise TypeError(f"Cannot serialize config field {path}: {exc}") from exc


def _jsonable(value: Any, *, opaque_repr: bool = True) -> Any:
  """Return a JSON-compatible value, omitting callable runtime hooks."""
  # Kept as the general serializer for internal compact search payloads.
  if isinstance(value, MakeableModel):
    result: dict[str, Any] = {}
    model_value = cast("MakeableModel[Any]", value)
    for name in type(model_value).model_fields:
      if name.startswith("_"):
        continue
      serialized = _jsonable(getattr(model_value, name), opaque_repr=opaque_repr)
      if serialized is not _OMIT:
        result[name] = serialized
    return result
  if callable(value):
    return _OMIT
  if isinstance(value, Mapping):
    mapping_value = cast("Mapping[Any, Any]", value)
    result = {}
    for key, item in mapping_value.items():
      serialized = _jsonable(item, opaque_repr=opaque_repr)
      if serialized is not _OMIT:
        result[str(key)] = serialized
    return result
  if isinstance(value, list | tuple):
    seq_value = cast("Sequence[Any]", value)
    return [
      serialized
      for item in seq_value
      if (serialized := _jsonable(item, opaque_repr=opaque_repr)) is not _OMIT
    ]
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, date | datetime):
    return value.isoformat()
  if isinstance(value, str | int | float | bool) or value is None:
    return value
  return repr(value) if opaque_repr else _OMIT


def _compact_default_jsonable(value: Any, active: set[int] | None = None) -> Any:
  """Serialize a compact default only when every part is representable."""
  if isinstance(value, float) and not math.isfinite(value):
    return _OMIT
  if isinstance(value, str | int | float | bool) or value is None:
    return value
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, date | datetime):
    return value.isoformat()
  if callable(value):
    return _OMIT

  if not isinstance(value, MakeableModel | Mapping | list | tuple):
    return _OMIT
  active = set() if active is None else active
  value_id = id(cast("Any", value))
  if value_id in active:
    return _OMIT
  active.add(value_id)
  try:
    if isinstance(value, MakeableModel):
      model_value = cast("MakeableModel[Any]", value)
      items = (
        (name, getattr(model_value, name))
        for name in type(model_value).model_fields
        if not name.startswith("_")
      )
    elif isinstance(value, Mapping):
      items = value.items()
    else:
      serialized = [_compact_default_jsonable(item, active) for item in value]
      return serialized if all(item is not _OMIT for item in serialized) else _OMIT

    result: dict[str, Any] = {}
    for key, item in items:
      if not isinstance(key, str | int | float | bool) or (
        isinstance(key, float) and not math.isfinite(key)
      ):
        return _OMIT
      serialized = _compact_default_jsonable(item, active)
      if serialized is _OMIT:
        return _OMIT
      result[str(key)] = serialized
    return result
  finally:
    active.remove(value_id)


def _target_module_is_main(target: Callable[..., Any]) -> bool:
  module = sys.modules.get(getattr(target, "__module__", ""))
  return isinstance(module, ModuleType) and module.__name__ == "__main__"
