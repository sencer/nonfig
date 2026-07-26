"""Search-space and flattened config helpers."""

# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast, get_args, get_origin

from pydantic_core import PydanticUndefined

from nonfig.extraction import has_hyper_marker
from nonfig.models import HyperMarker, MakeableModel

__all__ = [
  "LogScale",
  "LogScaleSpec",
  "Powers",
  "PowersSpec",
  "SearchParam",
  "Suggested",
  "SuggestedMetadata",
  "default_search_space",
  "flatten_config",
  "unflatten_config",
]


@dataclass(frozen=True)
class LogScaleSpec:
  """Log-scale search metadata with an optional base."""

  base: int | float

  def __post_init__(self) -> None:
    if self.base <= 0 or self.base == 1:
      raise ValueError("LogScale base must be positive and not equal to 1")


class LogScale:
  """Marker indicating search should sample this parameter on a log scale.

  Use bare ``LogScale`` for the default log-scale marker, or ``LogScale[2]``
  to specify a preferred base.
  """

  __slots__ = ()

  def __class_getitem__(cls, base: Any) -> LogScaleSpec:
    if not isinstance(base, int | float):
      raise TypeError(f"LogScale base must be numeric, got {type(base).__name__}")
    return LogScaleSpec(base=base)


@dataclass(frozen=True)
class PowersSpec:
  """Discrete values generated as ``base ** n`` for an inclusive exponent range."""

  base: int | float
  start: int
  stop: int
  step: int = 1

  def __post_init__(self) -> None:
    if self.step == 0:
      raise ValueError("Powers step must not be zero")
    if self.start < self.stop and self.step < 0:
      raise ValueError("Powers step must be positive for increasing ranges")
    if self.start > self.stop and self.step > 0:
      raise ValueError("Powers step must be negative for decreasing ranges")

  @property
  def values(self) -> tuple[int | float, ...]:
    """Expand the power series to concrete values."""
    end = self.stop + (1 if self.step > 0 else -1)
    return tuple(self.base**n for n in range(self.start, end, self.step))


class Powers:
  """Suggested search primitive for values of the form ``base ** n``.

  Usage:
    ```python
    lr: Hyper[float, Gt[0], Suggested[Powers[10, -5, -2]]] = 1e-3
    ```
  """

  __slots__ = ()

  def __class_getitem__(cls, args: Any) -> PowersSpec:
    if not isinstance(args, tuple):
      raise TypeError(
        "Powers requires Powers[base, start, stop] or Powers[base, start, stop, step]"
      )
    if len(args) not in (3, 4):
      raise TypeError("Powers requires 3 or 4 arguments: base, start, stop[, step]")
    base, start, stop, *rest = args
    step = rest[0] if rest else 1
    if not isinstance(base, int | float):
      raise TypeError(f"Powers base must be numeric, got {type(base).__name__}")
    if (
      not isinstance(start, int)
      or not isinstance(stop, int)
      or not isinstance(step, int)
    ):
      raise TypeError("Powers start, stop, and step must be integers")
    return PowersSpec(base=base, start=start, stop=stop, step=step)


@dataclass(frozen=True)
class SuggestedMetadata:
  """Metadata for search-space consumers that is not enforced by Config validation."""

  metadata: tuple[Any, ...]


class Suggested:
  """Marker for search metadata that should not be enforced by Config validation.

  Usage:
    ```python
    units: Hyper[int, Ge[16], Le[256], Suggested[32, 64, 128]] = 64
    window: Hyper[int, Ge[0], Suggested[Lt[100], MultipleOf[5]]] = 20
    ```
  """

  __slots__ = ()

  def __class_getitem__(cls, metadata: Any) -> SuggestedMetadata:
    if not isinstance(metadata, tuple):
      metadata = (metadata,)
    return SuggestedMetadata(cast("tuple[Any, ...]", metadata))


@dataclass(frozen=True)
class SearchParam:
  """A flattened search-space entry for one Config field."""

  annotation: Any
  default: Any = PydanticUndefined
  metadata: tuple[Any, ...] = ()
  suggested: tuple[Any, ...] = ()
  choices: tuple[Any, ...] = ()
  tags: tuple[str, ...] = ()


def _as_mapping(value: Any) -> dict[str, Any]:
  if isinstance(value, MakeableModel):
    return {name: getattr(value, name) for name in type(value).model_fields}
  if isinstance(value, dict):
    return cast("dict[str, Any]", value)
  raise TypeError(
    f"Expected a MakeableModel or dict, got {type(value).__name__}: {value!r}"
  )


def flatten_config(
  value: MakeableModel[Any] | dict[str, Any], *, sep: str = "__"
) -> dict[str, Any]:
  """Flatten nested config data using a separator.

  Example:
    ``{"a": {"b": 1}}`` becomes ``{"a__b": 1}``.
  """
  if not sep:
    raise ValueError("Flatten separator must not be empty")

  result: dict[str, Any] = {}

  def walk(prefix: str, item: Any) -> None:
    if isinstance(item, MakeableModel | dict):
      mapping = _as_mapping(item)
      if not mapping and prefix:
        result[prefix] = {}
        return
      for key, val in mapping.items():
        key_str = str(key)
        if sep in key_str:
          raise ValueError(
            f"Dictionary key {key_str!r} contains the flatten separator {sep!r}"
          )
        if prefix and key_str.isdigit():
          raise ValueError(
            f"Nested numeric dictionary key {key_str!r} is ambiguous with a list index"
          )
        path = f"{prefix}{sep}{key_str}" if prefix else key_str
        walk(path, val)
      return

    if isinstance(item, list | tuple):
      sequence = cast("list[Any] | tuple[Any, ...]", item)
      if not sequence and prefix:
        result[prefix] = []
        return
      for index, val in enumerate(sequence):
        path = f"{prefix}{sep}{index}" if prefix else str(index)
        walk(path, val)
      return

    result[prefix] = item

  walk("", value)
  return result


def _new_container(next_part: str) -> list[Any] | dict[str, Any]:
  return [] if next_part.isdigit() else {}


def _raise_path_conflict(path: str, existing: Any) -> None:
  raise ValueError(
    f"Cannot expand flattened config key {path!r}: a prefix already contains "
    + f"a {type(existing).__name__} value"
  )


def _set_path(
  container: list[Any] | dict[str, Any],
  parts: list[str],
  value: Any,
  path: str,
  assigned_paths: set[tuple[str, ...]],
) -> None:
  current: list[Any] | dict[str, Any] = container

  for index, part in enumerate(parts):
    is_last = index == len(parts) - 1
    next_part = "" if is_last else parts[index + 1]
    current_path = tuple(parts[: index + 1])

    if isinstance(current, list):
      if not part.isdigit():
        raise ValueError(f"Cannot use non-integer path segment {part!r} inside a list")
      list_index = int(part)
      while len(current) <= list_index:
        current.append(None)
      if is_last:
        if current[list_index] is not None or current_path in assigned_paths:
          _raise_path_conflict(path, current[list_index])
        current[list_index] = value
        assigned_paths.add(current_path)
      else:
        child = current[list_index]
        if current_path in assigned_paths:
          _raise_path_conflict(path, child)
        if child is None:
          child = _new_container(next_part)
          current[list_index] = child
        elif not isinstance(child, list | dict):
          _raise_path_conflict(path, child)
        current = cast("list[Any] | dict[str, Any]", child)
      continue

    if is_last:
      if part in current:
        _raise_path_conflict(path, current[part])
      current[part] = value
      assigned_paths.add(current_path)
    else:
      if current_path in assigned_paths:
        _raise_path_conflict(path, current[part])
      if part not in current:
        child = _new_container(next_part)
        current[part] = child
      else:
        child = current[part]
        if not isinstance(child, list | dict):
          _raise_path_conflict(path, child)
      current = cast("list[Any] | dict[str, Any]", child)


def unflatten_config(flat: dict[str, Any], *, sep: str = "__") -> dict[str, Any]:
  """Expand flattened config data into nested dictionaries/lists."""
  if not sep:
    raise ValueError("Flatten separator must not be empty")

  nested: dict[str, Any] = {}
  assigned_paths: set[tuple[str, ...]] = set()
  for key, value in flat.items():
    if not key:
      raise ValueError("Flattened config keys must not be empty")
    _set_path(nested, key.split(sep), value, key, assigned_paths)
  return nested


def _get_default(config_or_cls: Any, field_name: str, field_default: Any) -> Any:
  if isinstance(config_or_cls, MakeableModel):
    return getattr(config_or_cls, field_name)
  return field_default


def _literal_choices(annotation: Any) -> tuple[Any, ...]:
  if get_origin(annotation) is Literal:
    return get_args(annotation)
  return ()


def _search_param_from_field(field: Any, default: Any) -> SearchParam | None:
  values: dict[str, Any] = {"annotation": field.annotation}
  if default is not PydanticUndefined:
    values["default"] = default

  metadata: list[Any] = []
  suggested: list[Any] = []
  extra = getattr(field, "json_schema_extra", None)
  is_hyper = has_hyper_marker(field.annotation) or bool(
    isinstance(extra, dict) and cast("dict[str, Any]", extra).get("nonfig_hyper")
  )
  for meta in getattr(field, "metadata", ()):
    if (
      meta is HyperMarker
      or (isinstance(meta, type) and issubclass(meta, HyperMarker))
      or isinstance(meta, HyperMarker)
    ):
      is_hyper = True
    elif isinstance(meta, SuggestedMetadata):
      suggested.extend(meta.metadata)
    else:
      metadata.append(meta)

  if metadata:
    values["metadata"] = tuple(metadata)
  if suggested:
    values["suggested"] = tuple(suggested)
  choices = _literal_choices(field.annotation)
  if choices:
    values["choices"] = choices

  meaningful = set(values) - {"annotation", "default"}
  if not meaningful and not is_hyper:
    return None
  return SearchParam(**values)


def default_search_space(
  config_or_cls: MakeableModel[Any] | type[MakeableModel[Any]],
  *,
  sep: str = "__",
) -> dict[str, SearchParam]:
  """Return searchable fields for a config, including nested containers."""
  result: dict[str, SearchParam] = {}

  def walk_value(prefix: str, value: Any) -> None:
    if isinstance(value, MakeableModel):
      walk(prefix, value)
      return

    if isinstance(value, dict):
      for key, item in value.items():
        walk_value(f"{prefix}{sep}{key}", item)
      return

    if isinstance(value, list | tuple):
      for index, item in enumerate(cast("list[Any] | tuple[Any, ...]", value)):
        walk_value(f"{prefix}{sep}{index}", item)

  def walk(prefix: str, obj: MakeableModel[Any] | type[MakeableModel[Any]]) -> None:
    obj_cls = obj if isinstance(obj, type) else type(obj)
    for name, field in obj_cls.model_fields.items():
      default = _get_default(obj, name, field.default)
      path = f"{prefix}{sep}{name}" if prefix else name

      if isinstance(default, MakeableModel):
        walk(path, default)
        continue

      if isinstance(default, dict | list | tuple):
        walk_value(path, default)

      param = _search_param_from_field(field, default)
      if param is not None:
        result[path] = param

  walk("", config_or_cls)
  return result
